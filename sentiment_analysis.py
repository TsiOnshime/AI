import dotenv
import os
from transformers import pipeline
from openai import OpenAI

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')
        
        self.messages = [
            {
                'role': 'system',
                'content': '''Classify the sentiment of the text as positive, negative, r neutral'''
            },
             {
                'role': 'user',
                'content': 'it is a beautiful dress.'
            },
             {
                'role': 'assistant',
                'content': 'sentiment:positive'
            },
            {
                'role': 'user',
                'content': 'I had a terrible day.'
            },
            {
                'role': 'assistant',
                'content': 'sentiment:negative'
            },
             {
                'role': 'user',
                'content': 'it was an average experience, nothing special.'
            },
            {
                'role': 'assistant',
                'content': 'sentiment:neutral'
            }
        ]
    def sentiment_analysis(self, text):
        labels = ['positive', 'negative', 'neutral']
        
        result = self.classifier(text, labels)
        
        return result

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('the movie is perfect')
    
    print(sentiment)
    

if __name__ == '__main__':
    main()