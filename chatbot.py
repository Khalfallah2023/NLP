import telebot
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton
from threading import Lock
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string
import os
import joblib
import emoji
from pydub import AudioSegment
import speech_recognition as sr
from pydub import AudioSegment

#weisper

# Load the Telegram bot token from environment variable
TOKEN = '7896850201:AAHLpWyMX9ewe3KTEEDyul9I_9cDFBqzW2E'  # Replace with your actual token

if not TOKEN:
    raise ValueError("Bot token is not defined. Please set the TELEGRAM_BOT_TOKEN environment variable.")

bot = telebot.TeleBot(TOKEN)


# Load the models and vectorizers
try:
    model_tweet = joblib.load('pac.pkl')
    vectorizer_tweet = joblib.load('tfidf_v.pkl')
except (FileNotFoundError, pickle.PickleError) as e:
    raise RuntimeError(f"Error loading model or vectorizer: {e}")


# Téléchargement des ressources spécifiques de la bibliothèque NLTK
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('words')
nltk.download('wordnet')

# Initialisation du lemmatizer et des stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Dictionnaire des contractions
contractions_dict = {
    "ain't": "are not", "'s": " is", "aren't": "are not",
    "can't": "cannot", "can't've": "cannot have",
    "'cause": "because", "could've": "could have", "couldn't": "could not",
    "couldn't've": "could not have", "didn't": "did not", "doesn't": "does not",
    "don't": "do not", "hadn't": "had not", "hadn't've": "had not have",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would",
    "he'd've": "he would have", "he'll": "he will", "he'll've": "he will have",
    "how'd": "how did", "how'd'y": "how do you", "how'll": "how will",
    "i'd": "i would", "i'd've": "i would have", "i'll": "i will",
    "i'll've": "i will have", "i'm": "i am", "I've": "i have", "isn't": "is not",
    "it'd": "it would", "it'd've": "it would have", "it'll": "it will",
    "it'll've": "it will have", "let's": "let us", "ma'am": "madam",
    "mayn't": "may not", "might've": "might have", "mightn't": "might not",
    "mightn't've": "might not have", "must've": "must have", "mustn't": "must not",
    "mustn't've": "must not have", "needn't": "need not",
    "needn't've": "need not have", "o'clock": "of the clock", "oughtn't": "ought not",
    "oughtn't've": "ought not have", "shan't": "shall not", "sha'n't": "shall not",
    "shan't've": "shall not have", "she'd": "she would", "she'd've": "she would have",
    "she'll": "she will", "she'll've": "she will have", "should've": "should have",
    "shouldn't": "should not", "shouldn't've": "should not have", "so've": "so have",
    "that'd": "that would", "that'd've": "that would have", "there'd": "there would",
    "there'd've": "there would have", "they'd": "they would",
    "they'd've": "they would have", "they'll": "they will",
    "they'll've": "they will have", "they're": "they are", "they've": "they have",
    "to've": "to have", "wasn't": "was not", "we'd": "we would",
    "we'd've": "we would have", "we'll": "we will", "we'll've": "we will have",
    "we're": "we are", "we've": "we have", "weren't": "were not", "what'll": "what will",
    "what'll've": "what will have", "what're": "what are", "what've": "what have",
    "when've": "when have", "where'd": "where did", "where've": "where have",
    "who'll": "who will", "who'll've": "who will have", "who've": "who have",
    "why've": "why have", "will've": "will have", "won't": "will not",
    "won't've": "will not have", "would've": "would have", "wouldn't": "would not",
    "wouldn't've": "would not have", "y'all": "you all", "y'all'd": "you all would",
    "y'all'd've": "you all would have", "y'all're": "you all are",
    "y'all've": "you all have", "you'd": "you would", "you'd've": "you would have",
    "you'll": "you will", "you'll've": "you will have", "you're": "you are",
    "you've": "you have", "Today’s": "Today is"
}

def expand_contractions(text):
    """Expand contractions in the input text."""
    words = text.split()
    expanded_words = [contractions_dict.get(word, word) for word in words]
    return ' '.join(expanded_words)

def remove_punctuation(text):
    """Remove punctuation from the input text."""
    return text.translate(str.maketrans('', '', string.punctuation))

def convert_emojis_to_text(text):
    """Convert emojis to their descriptions."""
    return emoji.demojize(text, delimiters=(" ", " "))

def preprocess_text(text):
    """Preprocess the input text: expand contractions, remove punctuation, convert emojis to text, convert to lower case, remove stopwords, and lemmatize."""
    text = expand_contractions(text)
    text = remove_punctuation(text)
    text = convert_emojis_to_text(text)
    text = text.lower()
    tokens = text.split()
    filtered_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(filtered_tokens)



# Global user_answers dictionary and predictions
user_answers = {}
lock = Lock()

@bot.message_handler(commands=['start'])
def start_handler(message):
    """Handler for the /start command. Initiates the conversation."""
    markup = InlineKeyboardMarkup()
    ready_button = InlineKeyboardButton(text='Ready', callback_data='ready')
    markup.row(ready_button)
    bot.send_message(
        chat_id=message.chat.id,
        text=(
            'Hello and welcome to Hello Bot. To get started, I will be asking you four questions. '
            'Please take your time and feel free to answer each question. Are you ready?'
        ),
        reply_markup=markup
    )



def convert_audio_to_text(message):
    # Retrieve and download the audio file from Telegram
    file_info = bot.get_file(message.voice.file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    # Save the downloaded file locally
    with open("temp_audio.ogg", 'wb') as new_file:
        new_file.write(downloaded_file)

    # Convert OGG to WAV format
    audio = AudioSegment.from_file("temp_audio.ogg", format="ogg")
    audio.export("converted.wav", format="wav")

    # Recognize speech from the WAV file
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile("converted.wav") as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            
            return text
    except sr.UnknownValueError:
        return "Sorry, I could not understand the audio."
    except sr.RequestError:
        return "Sorry, there was an error with the audio service."
    finally:
        # Clean up temporary files
        os.remove("temp_audio.ogg")
        os.remove("converted.wav") 


@bot.callback_query_handler(func=lambda call: call.data == 'ready')
def ready_handler(call):
    """Handler for the 'Ready' button callback."""
    bot.answer_callback_query(callback_query_id=call.id)
    bot.send_message(chat_id=call.message.chat.id, text='How do you feel today?')
    user_answers['first_answer'] = ''
    bot.register_next_step_handler(call.message, get_first_answer)

def get_first_answer(message):
    if message.voice:
        """Handler for the first user response."""
        user_answer = convert_audio_to_text(message)
        user_answers['first_answer'] =preprocess_text(user_answer)
        bot.send_message(chat_id=message.chat.id, text='What do you believe is the cause of your current emotional condition?')
        bot.register_next_step_handler(message, get_second_answer)
    else:
        """Handler for the first user response."""
        user_answer = preprocess_text(message.text)
        user_answers['first_answer'] = user_answer
        bot.send_message(chat_id=message.chat.id, text='What do you believe is the cause of your current emotional condition?')
        bot.register_next_step_handler(message, get_second_answer)
    
def get_second_answer(message):
    if message.voice:
       """Handler for the second user response."""
       user_answer = convert_audio_to_text(message)
       user_answers['second_answer'] = preprocess_text(user_answer)
       bot.send_message(chat_id=message.chat.id, text='Can you provide a brief description of yourself?')
       bot.register_next_step_handler(message, get_third_answer)
    else:
        """Handler for the second user response."""
        user_answers['second_answer'] = preprocess_text(message.text)
        bot.send_message(chat_id=message.chat.id, text='Can you provide a brief description of yourself?')
        bot.register_next_step_handler(message, get_third_answer)


def get_third_answer(message):
    if message.voice:
        """Handler for the third user response."""
        user_answer = convert_audio_to_text(message)
        user_answers['third_answer'] = preprocess_text(user_answer)
        bot.send_message(chat_id=message.chat.id, text='How do you see the future?')
        bot.register_next_step_handler(message, get_fourth_answer)
    else:
        """Handler for the third user response."""
        user_answers['third_answer'] = preprocess_text(message.text)
        bot.send_message(chat_id=message.chat.id, text='How do you see the future?')
        bot.register_next_step_handler(message, get_fourth_answer) 



def get_fourth_answer(message):
    """Handler for the fourth user response and prediction generation."""
    with lock:
        if message.voice:
            user_answer = convert_audio_to_text(message)
            user_answers['fourth_answer'] = preprocess_text(user_answer)
        else:
            user_answers['fourth_answer'] = preprocess_text(message.text)
    bot.send_message(chat_id=message.chat.id, text='Thanks for your answers! We have all we need.')

    try:
        # Transform the answers using the vectorizer
        with lock:
            first = user_answers['first_answer']
            second = user_answers['second_answer']
            third = user_answers['third_answer']
            fourth = user_answers['fourth_answer']

        X_first = vectorizer_tweet.transform([first])
        X_second = vectorizer_tweet.transform([second])
        X_third = vectorizer_tweet.transform([third])
        X_fourth = vectorizer_tweet.transform([fourth])

        predictions = [
            model_tweet.predict(X_first)[0],
            model_tweet.predict(X_second)[0],
            model_tweet.predict(X_third)[0],
            model_tweet.predict(X_fourth)[0]
        ]

        # Print each prediction in the terminal
        print(f'First answer prediction: {predictions[0]}')
        print(f'Second answer prediction: {predictions[1]}')
        print(f'Third answer prediction: {predictions[2]}')
        print(f'Fourth answer prediction: {predictions[3]}')

        # Count the occurrences of each prediction
        prediction_counts = {p: predictions.count(p) for p in set(predictions)}

        # Find the most common prediction
        most_common_prediction = max(prediction_counts, key=prediction_counts.get)

        # Handle ties or close predictions
        if len(prediction_counts) > 1 and prediction_counts[most_common_prediction] == 2:
            if "Negatif" in prediction_counts and "Positif" in prediction_counts:
                final_prediction = "Neutre"
            elif "Negatif" in prediction_counts:
                final_prediction = "Negatif"
            elif "Positif" in prediction_counts:
                final_prediction = "Positif"
        else:
            final_prediction = most_common_prediction

        # Handle the final result
        handle_final_result(final_prediction, message)
    except Exception as e:
        bot.send_message(chat_id=message.chat.id, text=f'An error occurred: {str(e)}')

def handle_final_result(final_prediction, message):
    """Handle the final prediction result and send an appropriate message to the user."""
    if final_prediction == "Neutre":
        bot.send_message(chat_id=message.chat.id, text='-NEUTRAL-Based on our conversation, it seems like you are doing alright. Remember to take care of yourself and seek help if you ever feel overwhelmed.')
    elif final_prediction == "Positif":
        bot.send_message(chat_id=message.chat.id, text="-POSITIVE-Nothing is detected, it seems that you are doing well emotionally. Keep up the good work and don't hesitate to chat with me again if you ever want to talk.")
    elif final_prediction == "Negatif":
        bot.send_message(chat_id=message.chat.id, text='-NEGATIVE-Based on our conversation, it seems like you are not doing so well emotionally. Please remember that there is help available and don\'t hesitate to seek it out.')
    else:
        bot.send_message(chat_id=message.chat.id, text="I'm not sure how you feel.")

bot.polling()
#pip install pyTelegramBotAPI
#pip install nltk
#pip install pydub
#pip install pyTelegramBotAPI nltk scikit-learn joblib emoji pydub SpeechRecognition.