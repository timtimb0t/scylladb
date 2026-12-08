#
# Copyright (C) 2026-present ScyllaDB
#
# SPDX-License-Identifier: LicenseRef-ScyllaDB-Source-Available-1.1
#
import asyncio
import logging
import os
import uuid

from test.pylib.scylla_cluster_manager import ScyllaClusterManager
from test.cluster.util import new_test_keyspace

logger = logging.getLogger(__name__)


def files_containing(root: str, markers: dict[str, bytes]) -> dict[str, list[str]]:
    """Search every regular file under root for each marker. Returns, per marker name, sorted relative paths."""
    found = {name: [] for name in markers}
    overlap = max(len(m) for m in markers.values())
    for dirpath, _, names in os.walk(root):
        for name in names:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            pending = dict(markers)
            try:
                with open(path, 'rb') as f:
                    tail = b''
                    while pending and (chunk := f.read(1 << 20)):
                        window = tail + chunk
                        for marker_name in [n for n, m in pending.items() if m in window]:
                            found[marker_name].append(os.path.relpath(path, root))
                            del pending[marker_name]
                        tail = chunk[-overlap:]
            except FileNotFoundError:
                pass  # removed by compaction or commitlog recycling during the scan
    return {name: sorted(paths) for name, paths in found.items()}


async def test_encrypted_table_key_not_readable_through_large_data_records(manager: ScyllaClusterManager, tmpdir):
    """
    Reproducer for SCYLLADB-7027.

    A table created with scylla_encryption_options must not have its keys readable on disk.

    When an sstable has a cell over compaction_large_cell_warning_threshold_mb (1 MB by default),
    the sstable writer stores a large data record with the cell's partition key, clustering key
    and column name in the sstable's Scylla.db component (system.large_cells is a virtual table
    over these records). The encryption extension does not encrypt Scylla.db, which holds the
    encryption parameters themselves, so the partition key of an encrypted table may reach disk
    in plain text there.

    One node with system_info_encryption (so the commitlog is encrypted) holds three tables whose
    partition key is a unique marker:
    - plain_large: no encryption, a 2 MB cell. Control: its marker is found on disk, which shows
      the search sees plain sstable data.
    - encrypted_small: encryption, a small cell. Control: its marker is found nowhere, which
      shows the encryption setup works and nothing else on disk carries the key.
    - encrypted_large: encryption, a 2 MB cell. The checked claim: its marker is found nowhere.
    """
    cfg = {
        'system_info_encryption': {'enabled': True, 'key_provider': 'LocalFileSystemKeyProviderFactory'},
        'system_key_directory': os.path.join(tmpdir, 'system_keys'),
    }
    server = await manager.server_add(config=cfg)
    cql, _ = await manager.get_ready_cql([server])

    encryption = ("scylla_encryption_options = {'cipher_algorithm': 'AES/CBC/PKCS5Padding', 'secret_key_strength': 128, "
                  f"'key_provider': 'LocalFileSystemKeyProviderFactory', 'secret_key_file': '{tmpdir}/data_encryption_key'}}")
    # Compressed sstables would hide the marker of the plain control table.
    no_compression = "compression = {'sstable_compression': ''}"
    tables = {
        'plain_large': (no_compression, 2 << 20),
        'encrypted_small': (f"{no_compression} AND {encryption}", 16),
        'encrypted_large': (f"{no_compression} AND {encryption}", 2 << 20),
    }
    markers = {name: uuid.uuid4().hex for name in tables}

    async with new_test_keyspace(manager, "WITH replication = {'class': 'NetworkTopologyStrategy', 'replication_factor': 1}") as ks:
        for name, (options, cell_size) in tables.items():
            await cql.run_async(f"CREATE TABLE {ks}.{name} (pk text, ck int, v blob, PRIMARY KEY (pk, ck)) WITH {options}")
            insert = cql.prepare(f"INSERT INTO {ks}.{name} (pk, ck, v) VALUES (?, ?, ?)")
            await cql.run_async(insert, [markers[name], 1, b'\0' * cell_size])
        for name in tables:
            await manager.api.keyspace_flush(server.ip_addr, ks, name)

        # The precondition: both large cells were recorded as large, the small one was not.
        rows = await cql.run_async(f"SELECT table_name, partition_key FROM system.large_cells WHERE keyspace_name = '{ks}' ALLOW FILTERING")
        recorded = {r.table_name: r.partition_key for r in rows}
        logger.info("system.large_cells records for %s: %s", ks, recorded)
        assert recorded.keys() == {'plain_large', 'encrypted_large'}, f"unexpected large cell records: {recorded}"

        workdir = await manager.server_get_workdir(server.server_id)
        logger.info("Searching %s for the markers", workdir)
        found = await asyncio.to_thread(files_containing, workdir, {name: m.encode() for name, m in markers.items()})
        for name, paths in found.items():
            logger.info("Marker of %s found in %d file(s): %s", name, len(paths), paths)

        assert any(p.endswith('-Data.db') for p in found['plain_large']), \
            f"control failed: the search does not see plain sstable data: {found['plain_large']}"
        assert not found['encrypted_small'], \
            f"control failed: an encrypted table without large data has its key readable on disk: {found['encrypted_small']}"

        assert not found['encrypted_large'], \
            f"the partition key of an encrypted table with a large cell is readable on disk: {found['encrypted_large']}"
