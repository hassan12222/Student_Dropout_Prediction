import sqlite3
import os


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_FOLDER = os.path.join(
    BASE_DIR,
    "data"
)

DATABASE_PATH = os.path.join(
    DATABASE_FOLDER,
    "students.db"
)


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def init_database():

    # Create data folder
    os.makedirs(
        DATABASE_FOLDER,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            student_name TEXT NOT NULL,

            prediction TEXT NOT NULL,

            probability REAL NOT NULL,

            risk_level TEXT NOT NULL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
        """
    )

    connection.commit()

    connection.close()


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(
    student_name,
    prediction,
    probability,
    risk_level
):

    # Make sure database exists
    init_database()

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO predictions
        (
            student_name,
            prediction,
            probability,
            risk_level
        )

        VALUES (?, ?, ?, ?)
        """,
        (
            student_name,
            prediction,
            probability,
            risk_level
        )
    )

    connection.commit()

    connection.close()


# ============================================================
# GET PREDICTION HISTORY
# ============================================================

def get_predictions():

    # Make sure database exists
    init_database()

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            id,
            student_name,
            prediction,
            probability,
            risk_level,
            created_at
        FROM predictions
        ORDER BY created_at DESC
        """
    )

    records = cursor.fetchall()

    connection.close()

    return records