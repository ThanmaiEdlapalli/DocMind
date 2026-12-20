
# from pathlib import Path

# from sqlalchemy import create_engine
# from sqlalchemy.orm import DeclarativeBase, sessionmaker


# # 1. Define the database location
# BASE_DIR = Path(__file__).resolve().parent
# DATA_DIR = BASE_DIR / "data"

# DATA_DIR.mkdir(parents=True, exist_ok=True)

# DATABASE_URL = f"sqlite:///{DATA_DIR / 'docmind.db'}"


# # 2. Create the database engine
# engine = create_engine(
#     DATABASE_URL,
#     connect_args={"check_same_thread": False},
# )


# # 3. Create a session factory
# SessionLocal = sessionmaker(
#     bind=engine,
#     autoflush=False,
#     autocommit=False,
# )


# # 4. Create the base class for database models
# class Base(DeclarativeBase):
#     pass


# # 5. Provide database sessions to API endpoints
# def get_db():
#     db = SessionLocal()

#     try:
#         yield db
#     finally:
#         db.close()
        
# # 6. Create database tables
# def create_tables():
#     from backend import db_models

#     Base.metadata.create_all(bind=engine)



import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# Load environment variables from the project .env file
load_dotenv()

# Read PostgreSQL connection URL
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from the .env file")

# Create SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)

# Create database sessions
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


# Base class for all database models
class Base(DeclarativeBase):
    pass


# Dependency for FastAPI database endpoints
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# Create database tables
def create_tables():
    from backend import db_models

    Base.metadata.create_all(bind=engine)
