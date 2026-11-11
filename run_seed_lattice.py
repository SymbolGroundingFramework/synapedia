"""Run build_type_lattice seed against synapedia.db."""
import sqlite3, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import build_type_lattice as btl

db_path = "C:/glean/synapedia/synapedia.db"
print("Connecting to %s ..." % db_path)
conn = sqlite3.connect(db_path)
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA busy_timeout=10000")

btl.ensure_tables(conn)
btl.seed_tables(conn)

for table in ["semantic_type", "domain", "affordance", "type_affordance", "lattice_anchor"]:
    cnt = conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
    print("%s: %d rows" % (table, cnt))

conn.close()
print("Done.")