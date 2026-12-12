"""CPU fixtures for the single-arm Nsight Systems export (#2013)."""

import sqlite3
from contextlib import closing

import pytest

from checks._lane_trace import summarize_trace


def test_lane_aggregation_filters_threads_and_counts_calls_once(tmp_path):
    path = tmp_path / "score lanes.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INT, value TEXT);
            INSERT INTO StringIds VALUES (1, 'pthread_cond_timedwait'), (2, 'ioctl'),
                (3, 'take_gil.constprop.0'), (4, 'libcuda.so.1'), (5, 'pthread_mutex_unlock');
            CREATE TABLE OSRT_CALLCHAINS (id INT, symbol INT, module INT, unresolved INT);
            INSERT INTO OSRT_CALLCHAINS VALUES
                (11,3,0,0), (11,3,0,0), (12,3,0,1), (13,0,4,1), (14,1,0,0);
            CREATE TABLE OSRT_API (globalTid INT, start INT, end INT, nameId INT, callchainId INT);
            INSERT INTO OSRT_API VALUES
                (0x1000001,0,3000000,1,11), (0x1000002,0,1000000,1,12),
                (0x1000001,0,6000000,2,13), (0x1000001,0,2000000,2,NULL),
                (0x1000002,0,8000000,5,11), (0x1000003,0,9000000,1,11),
                (0x1000004,0,1000000,1,14);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (globalTid INT, start INT, end INT);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (0x1000002,100,2000100), (0x1000003,0,1000000);
        """)
    summary = summarize_trace(path, 2, lane_tids=[1, 2])
    assert summary["lock_wait"] == {"calls_per_case": 1, "ms_per_case": 2}
    assert summary["take_gil"] == {"calls_per_case": 0.5, "ms_per_case": 1.5}
    assert summary["unresolved_wait"]["ms_per_case"] == 0.5
    assert summary["ioctl"]["ms_per_case"] == 4
    assert summary["driver_ioctl"]["ms_per_case"] == 3
    assert summary["cuda_runtime"]["ms_per_case"] == 1
    assert summary["cuda_driver"] is None
    assert summarize_trace(path, 2)["take_gil"]["ms_per_case"] == 6
    assert summarize_trace(path, 2, lane_tids=[4])["take_gil"]["calls_per_case"] == 0
    assert summarize_trace(path, 2, lane_tids=[2, 4])["take_gil"] is None


def test_missing_trace_evidence_is_not_a_zero(tmp_path):
    path = tmp_path / "missing.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INT, value TEXT);
            INSERT INTO StringIds VALUES (1, 'pthread_mutex_lock'), (2, 'ioctl');
            CREATE TABLE OSRT_API (start INT, end INT, nameId INT);
            INSERT INTO OSRT_API VALUES (0,1000000,1), (0,2000000,2);
        """)
    summary = summarize_trace(path, 1)
    assert summary["take_gil"] is None
    assert summary["driver_ioctl"] is None
    assert summary["unresolved_wait"] == summary["lock_wait"]
    with pytest.raises(ValueError, match="positive repeats"):
        summarize_trace(path, 0)
