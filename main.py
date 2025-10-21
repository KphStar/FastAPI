from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Tuple, Optional
from datetime import datetime, timezone

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, ForeignKey, DateTime
)
from sqlalchemy.orm import (
    sessionmaker, relationship, declarative_base, Session
)

# -------------------------------
# Configuring Database (edit password if needed)
# -------------------------------
DATABASE_URL = "postgresql://postgres:Fall2025@localhost:5432/postgres"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# -------------------------------
# Database Models
# -------------------------------
class UserModel(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=True)
    ratings = relationship(
        "RatingModel", back_populates="user", cascade="all, delete-orphan"
    )

class MovieModel(Base):
    __tablename__ = "movies"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    genres = Column(String, nullable=True)
    ratings = relationship(
        "RatingModel", back_populates="movie", cascade="all, delete-orphan"
    )

class RatingModel(Base):
    __tablename__ = "ratings"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    movie_id = Column(Integer, ForeignKey("movies.id"), nullable=False)
    rating = Column(Float, nullable=False)
    # timezone-aware default
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("UserModel", back_populates="ratings")
    movie = relationship("MovieModel", back_populates="ratings")

# Create tables if they don't already exist
Base.metadata.create_all(bind=engine)

# -------------------------------
# FastAPI app + DB dependency
# -------------------------------
app = FastAPI(title="Movie Recommendation API")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def healthcheck():
    return {"status": "ok"}

# -------------------------------
# Pydantic Schemas
# -------------------------------
class UserCreate(BaseModel):
    id: int
    name: Optional[str] = None

class RatingCreate(BaseModel):
    user_id: int
    movie_id: int
    rating: float
    timestamp: Optional[datetime] = None

# -------------------------------
# Helper: User-Item Matrix
# -------------------------------
def build_user_item_matrix(db: Session) -> pd.DataFrame:
    ratings = db.query(RatingModel).all()
    ratings_list = [
        {"user_id": r.user_id, "movie_id": r.movie_id, "rating": r.rating}
        for r in ratings
    ]
    if not ratings_list:
        raise HTTPException(status_code=404, detail="No ratings found in database.")
    df = pd.DataFrame(ratings_list)
    return df.pivot(index="user_id", columns="movie_id", values="rating").fillna(0)

# -------------------------------
# KNN Recommender
# -------------------------------
def generate_recommendations_knn(
    db: Session,
    target_user_id: int,
    n_neighbors: int = 10,
    top_n: int = 5
) -> List[Tuple[int, float]]:
    uim = build_user_item_matrix(db)
    if target_user_id not in uim.index:
        raise HTTPException(status_code=404, detail="Target user has no ratings.")

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=n_neighbors)
    knn.fit(uim)

    target_vec = uim.loc[target_user_id].values.reshape(1, -1)
    _, indices = knn.kneighbors(target_vec, n_neighbors=n_neighbors)
    similar_user_ids = [uid for uid in uim.index[indices.flatten()].tolist()
                        if uid != target_user_id]

    # movies already rated by the target
    target_rated = set(uim.loc[target_user_id][uim.loc[target_user_id] > 0].index.tolist())

    # neighbor ratings
    all_ratings = pd.DataFrame(
        [{"user_id": r.user_id, "movie_id": r.movie_id, "rating": r.rating}
         for r in db.query(RatingModel).all()]
    )
    neighbor_ratings = all_ratings[all_ratings["user_id"].isin(similar_user_ids)]
    neighbor_ratings = neighbor_ratings[~neighbor_ratings["movie_id"].isin(target_rated)]
    if neighbor_ratings.empty:
        raise HTTPException(status_code=404, detail="Not enough data for recommendations.")

    scores = neighbor_ratings.groupby("movie_id")["rating"].mean().sort_values(ascending=False)
    return list(scores.head(top_n).items())

# -------------------------------
# Basic Endpoints
# -------------------------------
@app.get("/users")
def list_users(db: Session = Depends(get_db)):
    return [{"id": u.id, "name": u.name} for u in db.query(UserModel).all()]

@app.post("/users", status_code=201)
def create_user(payload: UserCreate, db: Session = Depends(get_db)):
    if db.query(UserModel).filter(UserModel.id == payload.id).first():
        raise HTTPException(status_code=409, detail="User id already exists")
    user = UserModel(id=payload.id, name=payload.name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "name": user.name}

@app.get("/movies")
def list_movies(limit: int = 50, db: Session = Depends(get_db)):
    movies = db.query(MovieModel).limit(limit).all()
    return [{"id": m.id, "title": m.title, "genres": m.genres} for m in movies]

@app.post("/ratings", status_code=201)
def create_rating(payload: RatingCreate, db: Session = Depends(get_db)):
    if not db.query(UserModel).filter(UserModel.id == payload.user_id).first():
        raise HTTPException(status_code=404, detail="User not found")
    if not db.query(MovieModel).filter(MovieModel.id == payload.movie_id).first():
        raise HTTPException(status_code=404, detail="Movie not found")

    ts = payload.timestamp or datetime.now(timezone.utc)
    r = RatingModel(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        rating=payload.rating,
        timestamp=ts,
    )
    db.add(r)
    db.commit()
    db.refresh(r)
    return {"id": r.id}

@app.get("/recommendations/{user_id}")
def recommendations(user_id: int, top_n: int = 5, db: Session = Depends(get_db)):
    recs = generate_recommendations_knn(db, user_id, top_n=top_n)
    return [{"movie_id": int(mid), "predicted_rating": float(score)} for mid, score in recs]
