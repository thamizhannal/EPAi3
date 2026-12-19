import sqlite3

def create_and_insert_employee():
    conn = None
    try:
        conn = sqlite3.connect('app_date.db')
        conn.execute('CREATE TABLE IF NOT EXISTS employees (id INTEGER PRIMARY KEY, name TEXT, salary REAL, address, dept_name TEXT)')
        conn.execute("INSERT INTO employees (name, salary, address, dept_name) VALUES ('John Doe', 50000, '123 Main St', 'Engineering')")
        conn.execute("INSERT INTO employees (name, salary, address, dept_name) VALUES ('Mike', 10000, '123 St Paul', 'Sales')")
        conn.commit()
        print("Employee Table created and records inserted successfully.")
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        if conn:
            conn.rollback()
            print("Rolled back the transaction due to error.")
    finally:
        if conn:
            conn.close()
            print("Database connection closed!")    

def read_employees():
    conn = None
    db_name = 'app_date.db'
    cursor = None
    try:
        conn = sqlite3.connect(db_name)
        cursor = conn.execute("SELECT * FROM employees")
        for row in cursor:
            print(f"ID: {row[0]}, Name: {row[1]}, Salary: {row[2]}, Address: {row[3]}, Department: {row[4]}")
        cursor.close()
    except sqlite3.Error as e:
        print(f"Database reading error: {e}")
    finally:
        if cursor:
            cursor.close()
            print("{db_name} Cursor closed!")
        if conn:
            conn.close()
            print("Database {db_name} connection closed!")
            

if __name__ == '__main__':
    create_and_insert_employee()
    read_employees()
