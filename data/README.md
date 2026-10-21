# Third-party input

The SATLIB instance is deliberately not redistributed. Public download availability does not establish redistribution permission; the official benchmark page contains attribution but no clear redistribution license for this instance.

Run `python experiments/run.py fetch-data` to download the authoritative archive, verify its SHA-256, extract only `uf50-01.cnf`, and verify that file's SHA-256. Existing files are checked, never silently trusted. The cache is ignored by Git. Alternatively set `DRC_INSTANCE` to a previously downloaded, checksum-verified copy.

Source: https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html

Archive: https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/uf50-218.tar.gz

Archive SHA-256: `a40862e52dfdce78620b037254579a02dbda8182d2879433658a4c15cb00327c`

Instance SHA-256: `cf33c163b99d2a10e25dff937fdc76db79e45079116c0890d130219666fd3ba5`

Attribution: Holger H. Hoos and Thomas Stützle, SATLIB benchmark repository, uniform random 3-SAT family uf50-218, instance uf50-01 (50 variables, 218 clauses). Original file comments are preserved by extraction. Downloaded scholarly articles and third-party software are not bundled. Python dependencies retain their own licenses.
