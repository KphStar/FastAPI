from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sqlalchemy import create_engine, Column, Integer, String, Float,

ForeignKey, DateTime
from sqlalchemy.orm import sessionmaker, relationship, Session,

declarative_base
# -------------------------------
# Configuring Database
# -------------------------------
DATABASE_URL = "postgresql://postgres:Fall2025@localhost:5432/postgres"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False,
                            bind=engine)
Base = declarative_base()


# -------------------------------
# Database Models
# -------------------------------
class UserModel(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=True)
    ratings = relationship("RatingModel", back_populates="user",
                           cascade="all, delete-orphan")


class MovieModel(Base):
    __tablename__ = "movies"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    genres = Column(String, nullable=True)
    ratings = relationship("RatingModel", back_populates="movie",
                           cascade="all, delete-orphan")


class RatingModel(Base):
    __tablename__ = "ratings"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    movie_id = Column(Integer, ForeignKey("movies.id"), nullable=False)
    rating = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

    user = relationship("UserModel", back_populates="ratings")
    movie = relationship("MovieModel", back_populates="ratings")


# Create tables if they don't already exist
Base.metadata.create_all(bind=engine)