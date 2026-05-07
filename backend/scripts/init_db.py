from __future__ import annotations

from backend.app.config import Settings
from backend.app.database import Base, make_engine, make_session_factory
from backend.app.services.ingest import ingest_all


def main() -> None:
    settings = Settings.from_env()
    settings.ensure_directories()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    session_factory = make_session_factory(engine)
    with session_factory() as session:
        result = ingest_all(session, settings)
    print("Database initialized.")
    print(result)


if __name__ == "__main__":
    main()
