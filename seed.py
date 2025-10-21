import pandas as pd
from datetime import datetime, timezone
from main import Base, engine, SessionLocal, UserModel, MovieModel, RatingModel


def seed_database_bulk():
    # Create tables if they don't exist
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        # Read CSV files (must be in the same folder as this script)
        movies_df = pd.read_csv("movies.csv")   # columns: movieId,title,genres
        ratings_df = pd.read_csv("ratings.csv") # columns: userId,movieId,rating,timestamp

        # --- Bulk Insert Movies ---
        movies_data = [
            {"id": int(row["movieId"]), "title": row["title"], "genres": row.get("genres", None)}
            for _, row in movies_df.iterrows()
        ]
        if movies_data:
            db.bulk_insert_mappings(MovieModel, movies_data)
            db.commit()  # Commit movies first

        # --- Bulk Insert Users (unique from ratings) ---
        unique_user_ids = ratings_df["userId"].unique()
        users_data = [{"id": int(user_id)} for user_id in unique_user_ids]
        if users_data:
            db.bulk_insert_mappings(UserModel, users_data)
            db.commit()

        # --- Bulk Insert Ratings ---
        ratings_data = []
        for _, row in ratings_df.iterrows():
            # Convert unix timestamp to timezone-aware datetime
            try:
                ts = float(row["timestamp"])
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            except Exception:
                dt = datetime.now(timezone.utc)

            ratings_data.append({
                "user_id": int(row["userId"]),
                "movie_id": int(row["movieId"]),
                "rating": float(row["rating"]),
                "timestamp": dt,
            })

        if ratings_data:
            db.bulk_insert_mappings(RatingModel, ratings_data)
            db.commit()

        print("Database seeding complete using bulk inserts!")

    except Exception as e:
        db.rollback()
        print("Error seeding database:", e)
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed_database_bulk()
