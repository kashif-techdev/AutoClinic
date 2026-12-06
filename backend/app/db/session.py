"""SQLAlchemy engine and session factory."""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionFactory: sessionmaker[Session] = sessionmaker(
    bind=engine,
    expire_on_commit=False,
)
