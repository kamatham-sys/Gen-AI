"""
Text normalization utilities for the RAG project.

Install dependencies:
    pip install nltk emoji contractions textblob

NLTK resources (download once when internet access is available):
    python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('wordnet'); nltk.download('omw-1.4')"

The module does not download corpora or start an input loop when imported.
"""

import re
import string

import nltk
import emoji
import contractions
from nltk.stem import (
    PorterStemmer,
    SnowballStemmer,
    LancasterStemmer,
    WordNetLemmatizer,
)
from nltk.tokenize import wordpunct_tokenize
from textblob import TextBlob


class User_Assistant_Chatbot:
    def __init__(self, correct_spelling=False):
        self.porter_stemmer = PorterStemmer()
        self.snowball_stemmer = SnowballStemmer("english")
        self.lancaster_stemmer = LancasterStemmer()
        self.wordnet_lemmatizer = WordNetLemmatizer()
        self.correct_spelling = correct_spelling

    def lower_case_conversion(self, user_input):
        return str(user_input).lower()

    def remove_unwanted_space(self, user_input):
        return re.sub(r"\s+", " ", user_input).strip()

    def remove_special_chars(self, user_input):
        # Keep letters, numbers, whitespace, and basic sentence punctuation.
        return re.sub(r"[^\w\s.,!?;:'-]", "", user_input)

    def remove_url(self, user_input):
        # Remove complete URLs, not ordinary domain suffixes such as ".com".
        pattern = r"(?:https?://|www\.)\S+"
        return re.sub(pattern, " ", user_input, flags=re.IGNORECASE)

    def remove_html_tag(self, user_input):
        return re.sub(r"<[^>]*>", " ", user_input)

    def remove_duplicate_sentence(self, user_input):
        # Remove repeated full sentences while preserving the original order.
        sentences = re.split(r"(?<=[.!?])\s+", user_input.strip())
        unique_sentences = []
        seen = set()

        for sentence in sentences:
            cleaned = sentence.strip()
            if not cleaned:
                continue

            key = re.sub(r"\s+", " ", cleaned).casefold()
            if key not in seen:
                seen.add(key)
                unique_sentences.append(cleaned)

        return " ".join(unique_sentences)

    def replace_emojis(self, user_input):
        # Retained for compatibility with the earlier file.
        # Replaces each emoji with a space rather than a question mark.
        return emoji.replace_emoji(user_input, replace=" ")

    def remove_emojis(self, user_input):
        # Remove emojis. Do not demojize them into words such as ":smile:".
        return emoji.replace_emoji(user_input, replace="")

    def text_blob(self, user_input):
        # Spelling correction can change technical terms and names.
        # It is therefore optional and disabled by default.
        if not self.correct_spelling:
            return user_input
        return str(TextBlob(user_input).correct())

    def expand_contractions(self, user_input):
        return contractions.fix(user_input)

    def contractions(self, user_input):
        # Compatibility alias for the method name in the original file.
        return self.expand_contractions(user_input)

    def punctuations(self, user_input):
        # Remove punctuation characters while keeping word separation.
        punctuation_pattern = "[" + re.escape(string.punctuation) + "]"
        return re.sub(punctuation_pattern, " ", user_input)

    def _tokenize(self, user_input):
        # wordpunct_tokenize does not require the punkt sentence tokenizer data.
        return wordpunct_tokenize(user_input)

    def porter_stemming(self, user_input):
        tokens = self._tokenize(user_input)
        return " ".join(self.porter_stemmer.stem(token) for token in tokens)

    def snowball_stemming(self, user_input):
        tokens = self._tokenize(user_input)
        return " ".join(self.snowball_stemmer.stem(token) for token in tokens)

    def lancaster_stemming(self, user_input):
        tokens = self._tokenize(user_input)
        return " ".join(self.lancaster_stemmer.stem(token) for token in tokens)

    def lemmatization(self, user_input):
        tokens = self._tokenize(user_input)

        try:
            pos_tags = nltk.pos_tag(tokens)
        except LookupError:
            # If the NLTK POS tagger is not installed, use noun as a safe fallback.
            pos_tags = [(word, "NN") for word in tokens]

        result = []

        for word, tag in pos_tags:
            if tag.startswith("J"):
                pos = "a"
            elif tag.startswith("V"):
                pos = "v"
            elif tag.startswith("R"):
                pos = "r"
            else:
                pos = "n"

            try:
                lemma = self.wordnet_lemmatizer.lemmatize(word, pos)
            except LookupError:
                # WordNet data is optional at runtime; preserve the token if unavailable.
                lemma = word

            result.append(lemma)

        return " ".join(result)

    def text_normalization(self, user_input):
        if not isinstance(user_input, str):
            raise TypeError(
                "text_normalization() expects a string. "
                "For LangChain Documents, normalize each document.page_content."
            )

        # Order matters: remove markup/URLs, expand contractions, then clean text.
        user_input = self.remove_html_tag(user_input)
        user_input = self.remove_url(user_input)
        user_input = self.expand_contractions(user_input)
        user_input = self.remove_emojis(user_input)
        user_input = self.lower_case_conversion(user_input)
        user_input = self.remove_special_chars(user_input)
        user_input = self.remove_unwanted_space(user_input)
        user_input = self.remove_duplicate_sentence(user_input)
        user_input = self.punctuations(user_input)
        user_input = self.remove_unwanted_space(user_input)
        user_input = self.text_blob(user_input)
        user_input = self.lemmatization(user_input)
        return self.remove_unwanted_space(user_input)


def main():
    bot = User_Assistant_Chatbot()

    while True:
        user_input = input("User Query (type 'exit' to quit): ").strip()

        if user_input.lower() == "exit":
            print("Chatbot Closed!")
            break

        if not user_input:
            print("Please enter some text.")
            continue

        try:
            result = bot.text_normalization(user_input)
            print("Normalized Text:", result)
        except Exception as error:
            print("Could not normalize the text:", error)


if __name__ == "__main__":
    main()
