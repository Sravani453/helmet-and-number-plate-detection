import sqlite3

conn = sqlite3.connect("violations.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plate TEXT NOT NULL,
    phone TEXT NOT NULL,
    fine INTEGER NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()
conn.close()
print("✓ Database initialized successfully")
