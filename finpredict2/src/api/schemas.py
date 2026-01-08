from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import datetime

class UserBase(BaseModel):
    username: str
    email: EmailStr

class UserCreate(UserBase):
    password: str

class User(UserBase):
    id: int
    is_active: bool
    initial_capital: Optional[float] = None

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None

class UserUpdateCapital(BaseModel):
    initial_capital: float

class InvestmentPrediction(BaseModel):
    roi_percentage: float
    final_capital: float
    predicted_return: float
    duration_days: int
    direction: int
    interpretation: str
    predicted_price: float
    recommendation: str

class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None

class ChatResponse(BaseModel):
    response: str

class SimulationBase(BaseModel):
    ticker: str
    amount: float
    days: int
    roi_percentage: float
    final_capital: float
    predicted_price: float
    interpretation: str

class SimulationCreate(SimulationBase):
    pass

class Simulation(SimulationBase):
    id: int
    user_id: int
    created_at: datetime

    class Config:
        from_attributes = True
