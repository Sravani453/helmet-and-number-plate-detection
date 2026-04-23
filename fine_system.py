import sqlite3

def add_fine(plate,phone,amount):

    conn = sqlite3.connect("violations.db")

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS fines(
    plate TEXT,
    phone TEXT,
    amount INTEGER
    )
    """)

    cursor.execute(
    "INSERT INTO fines VALUES (?,?,?)",
    (plate,phone,amount)
    )

    conn.commit()

    conn.close()

    print("Fine added:",plate)