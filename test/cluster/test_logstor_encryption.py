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
    """
    Search every regular file under root for each marker.

    Returns, per marker name, the sorted paths (relative to root) of the files whose content includes it.
    """
    found: dict[str, list[str]] = {name: [] for name in markers}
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


async def test_logstor_table_data_is_encrypted_at_rest(manager: ScyllaClusterManager, tmpdir):
    """
    Reproducer for SCYLLADB-6918.

    A table created with scylla_encryption_options must not keep its data readable on disk,
    whichever storage engine it uses.

    One node with the commitlog encrypted (system_info_encryption) holds four tables, each with
    one row carrying a unique marker: a regular and a logstor table without encryption, and a
    regular and a logstor table with scylla_encryption_options. After a flush, every file in the
    node's working directory is searched for the markers.

    The two tables without encryption are controls: their markers must be found, which shows that
    the search sees plain data in sstables and in logstor files. The encrypted regular table is
    the third control: its marker must be absent, which shows that the encryption setup works
    and that nothing outside the table's own files leaks it. The checked claim is that the marker
    of the encrypted logstor table is absent too.
    """
    cfg = {
        'experimental_features': ['logstor'],
        # A bounded logstor area keeps the search short: the files are sparse, but they are read in full.
        'logstor_disk_size_in_mb': 256,
        # Per-table options do not cover the commitlog; it is encrypted only by system_info_encryption.
        'system_info_encryption': {'enabled': True, 'key_provider': 'LocalFileSystemKeyProviderFactory'},
        'system_key_directory': os.path.join(tmpdir, 'system_keys'),
    }
    server = await manager.server_add(config=cfg)
    cql, _ = await manager.get_ready_cql([server])

    encryption = ("scylla_encryption_options = {'cipher_algorithm': 'AES/CBC/PKCS5Padding', 'secret_key_strength': 128, "
                  f"'key_provider': 'LocalFileSystemKeyProviderFactory', 'secret_key_file': '{tmpdir}/data_encryption_key'}}")
    # Compressed sstables would hide the marker of the regular control table.
    no_compression = "compression = {'sstable_compression': ''}"
    logstor = "storage_engine = 'logstor'"
    tables = {
        'sst_plain': no_compression,
        'sst_encrypted': f"{no_compression} AND {encryption}",
        'logstor_plain': logstor,
        'logstor_encrypted': f"{logstor} AND {encryption}",
    }
    markers = {name: f"{name}_{uuid.uuid4().hex}" for name in tables}

    async with new_test_keyspace(manager, "WITH replication = {'class': 'NetworkTopologyStrategy', 'replication_factor': 1}"
                                          " AND tablets = {'initial': 1}") as ks:
        for name, options in tables.items():
            await cql.run_async(f"CREATE TABLE {ks}.{name} (pk text PRIMARY KEY, v text) WITH {options}")
            await cql.run_async(f"INSERT INTO {ks}.{name} (pk, v) VALUES ('{markers[name]}_pk', '{markers[name]}_v')")

        # The precondition of the claim: the schema records both encrypted tables as encrypted.
        for name in ('sst_encrypted', 'logstor_encrypted'):
            row = (await cql.run_async(f"SELECT extensions FROM system_schema.tables WHERE keyspace_name = '{ks}' AND table_name = '{name}'"))[0]
            assert 'scylla_encryption_options' in row.extensions, f"{name} was created without encryption options: {row.extensions}"

        logger.info("Flushing memtables and the logstor write buffer")
        await manager.api.keyspace_flush(server.ip_addr, ks, 'sst_plain')
        await manager.api.keyspace_flush(server.ip_addr, ks, 'sst_encrypted')
        await manager.api.logstor_flush(server.ip_addr)

        workdir = await manager.server_get_workdir(server.server_id)
        logger.info("Searching %s for the markers", workdir)
        found = await asyncio.to_thread(files_containing, workdir, {name: marker.encode() for name, marker in markers.items()})
        for name, paths in found.items():
            logger.info("Marker of %s found in %d file(s): %s", name, len(paths), paths)

        assert any(p.startswith('data' + os.sep) for p in found['sst_plain']), \
            f"control failed: the search does not see plain data in sstables: {found['sst_plain']}"
        assert any(p.startswith('logstor' + os.sep) for p in found['logstor_plain']), \
            f"control failed: the search does not see plain data in logstor files: {found['logstor_plain']}"
        assert not found['sst_encrypted'], \
            f"control failed: a regular encrypted table has readable data on disk: {found['sst_encrypted']}"

        assert not found['logstor_encrypted'], \
            f"SCYLLADB-6918: a logstor table with scylla_encryption_options keeps its data readable on disk: {found['logstor_encrypted']}"
