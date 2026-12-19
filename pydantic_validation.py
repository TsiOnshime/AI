from pydantic import BaseModel, Field

class User(BaseModel):
    id: int
    name: str = Field(min_length=2, max_length=50, description="the user's full name", examples=['Alice', 'John'])
    age: int = Field(ge=0, le=120)
    
user = User(
    id='1',
    name='Alice',
    age='25'
)


print(user)