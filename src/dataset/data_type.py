from pydantic import BaseModel

class StockDataType(BaseModel):
    stock_id: str
    x_data: list
    y_data: list