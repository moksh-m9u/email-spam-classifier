from pydantic import BaseModel, Field

class user_input(BaseModel):
    text: str = Field(..., description="The SMS or email text to classify as spam or ham.")
