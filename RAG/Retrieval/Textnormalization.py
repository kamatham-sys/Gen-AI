import nltk
from nltk.stem import PorterStemmer,SnowballStemmer,LancasterStemmer,WordNetLemmatizer
from nltk import word_tokenize
import re
import emoji
import contractions
import string
from string import punctuation
from textblob import TextBlob

nltk.download('wordnet')
nltk.download('advanced_perceptron_tagger_eng')
nltk.download('advanced_perceptron_tagger')
nltk.download('punkt')
nltk.download('punkt_tab')


class User_Assistant_Chatbot:
      def __init__(self):
           self.porter_stemmer=PorterStemmer()
           self.snowball_stemmer=SnowballStemmer('english')
           self.lancaster_stemmer=LancasterStemmer()
           self.wordnet_lemmatizer=WordNetLemmatizer()
           
      def lower_case_conversion(self,user_input):
           return user_input.lower()
      def remove_unwanted_space(self, user_input):
           return re.sub(r'\s+', ' ', user_input).strip()

      def remove_special_chars(self,user_input):
                    user_input=re.sub(r'[^\w\s\.]+','',user_input)
                    return user_input
      def remove_url(self,user_input):
                    user_input=re.sub(r'\.[A-Za-z]{2,3}','',user_input)
                    return user_input
      def remove_html_tag(self,user_input):
                    user_input=re.sub(r'<[^>]+>','',user_input)
                    return user_input
      def remove_duplicate_sentence(self,user_input):
                    sentences=user_input.split()
                    result=[]
                    for sentence in sentences:
                            if sentence not in result:
                                   result.append(sentence)
                    return ''.join(result)
      def replace_emojis(self,user_input):
              user_input=emoji.replace_emoji(user_input,'?')
              return user_input

      def remove_emojis(self,user_input):
              user_input=emoji.demojize(user_input)
              return user_input
      def text_blob(self,user_input):
              
              text=TextBlob(user_input)
              return str(text.correct())
      def contractions(self,user_input):
              return contractions.fix(user_input).strip()
      def punctuations(self,user_input):
              punc=string.punctuation

              user_input=re.sub('{punc}+','',user_input)
              return user_input
      def porter_stemming(self,user_input):
            tokens=nltk.word_tokenize(user_input)
            result=[]
            for token in tokens:
                      result.append(self.porter_stemmer.stem(token))
            return ' '.join(result)

      def snowball_stemming(self,user_input):
                  tokens=nltk.word_tokenize(user_input)
                  result=[]
                  for token in tokens:
                            result.append(self.snowball_stemmer.stem(token))
                  return ' '.join(result)
      def lancaster_stemming(self,user_input):
                  tokens=nltk.word_tokenize(user_input)
                  result=[]
                  for token in tokens:
                            result.append(self.lancaster_stemmer.stem(token))
                  return ' '.join(result)
                
      def lemmatization(self, user_input):

            tokens = nltk.word_tokenize(user_input)
            pos_tags = nltk.pos_tag(tokens)

            result = []

            for word, tag in pos_tags:

                if tag.startswith('J'):
                    pos = 'a'
                elif tag.startswith('V'):
                    pos = 'v'
                elif tag.startswith('R'):
                    pos = 'r'
                else:
                    pos = 'n'

                result.append(
                            self.wordnet_lemmatizer.lemmatize(word, pos)
                ) 

            return ' '.join(result)

      def text_normalization(self, user_input):

            user_input = self.lower_case_conversion(user_input)
            user_input = self.remove_unwanted_space(user_input)
            user_input = self.remove_url(user_input)
            user_input = self.remove_html_tag(user_input)
            user_input = self.remove_special_chars(user_input)
            user_input = self.remove_duplicate_sentence(user_input)
            user_input = self.replace_emojis(user_input)
            user_input = self.remove_emojis(user_input)
            user_input = self.contractions(user_input)
            user_input = self.punctuations(user_input)
            user_input = self.text_blob(user_input)
            user_input = self.lemmatization(user_input)

            return user_input

bot = User_Assistant_Chatbot()

while True:

    user_input = input('User Query:- ')

    if user_input.lower() == 'exit':
        print('Chatbot Closed!')
        break

    result = bot.text_normalization(user_input)

    print('Normalized Text:-', result)