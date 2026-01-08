from sqlalchemy import Boolean, Column, Integer, String, Float, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from .database import Base
from datetime import datetime

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    is_active = Column(Boolean, default=True)
    initial_capital = Column(Float, default=0.0, nullable=True)

    simulations = relationship("Simulation", back_populates="owner")

class Simulation(Base):
    __tablename__ = "simulations"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String)
    amount = Column(Float)
    days = Column(Integer)
    roi_percentage = Column(Float)
    final_capital = Column(Float)
    predicted_price = Column(Float)
    interpretation = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    user_id = Column(Integer, ForeignKey("users.id"))

    owner = relationship("User", back_populates="simulations")
