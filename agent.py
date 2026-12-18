import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_exa import ExaSearchResults

dotenv.load_dotenv()
SYSTEM_PROMPT = """
You are a helpful research assistant.

Rules:
1. Give short, clear answers.
2. You MUST use the Exa search tool when answering questions about:
   - People and their biographies.
   - Education and employment history.
   - Where someone is from.
   - Companies and organizations.
   - Recent events and current information.
3. Never answer these questions using your internal knowledge alone.
4. Base your answers on the search results.
5. If you cannot find reliable information, say so.
6. Use the weather tool when the user asks about weather.
"""

def get_weather(city: str) -> dict:
    '''get the current weather fro a city
    Args: 
        city: the name of the city
    '''
    print('called')
    return {'city': city, 'weather': 'sunny, 22°C'}
search_tool = ExaSearchResults(max_results=1)

class Agent:
    def __init__(self):
        
        self.llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.5)
        
        self.messages = [
            SystemMessage(SYSTEM_PROMPT)
        ]
        
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )
        
    def chat_loop(self):
        while True:
            user_input = input('ask something(type "q" to terminate): ').strip().lower()
            
            if user_input == "q":
                print("good luck")
                break
            self.messages.append(HumanMessage(user_input))
            response = self.agent.invoke({'messages':self.messages})
            self.messages.append(response['messages'][-1])
            print(response['messages'][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()
    
if __name__ == "__main__":
    main()