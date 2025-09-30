import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from colorama import init, Fore
import random
import time
import sys

init(autoreset=True)

def load_data(file_path='imdb_top_1000.csv'):
    df = pd.read_csv(file_path)
    df['combined_features'] = df['Genre'].fillna('') + ' ' + df['Overview'].fillna('')
    return df

movies_df = load_data()

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movies_df['combined_features'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def list_genres(df):
    return sorted(set(genre.strip() for sublist in df['Genre'].dropna().str.split(', ') for genre in sublist))

genres = list_genres(movies_df)

def ai_recommendations(genre=None, mood=None, rating=None, top_n=5):
    filtered = movies_df.copy()
    if genre:
        filtered = filtered[filtered['Genre'].str.contains(genre, case=False, na=False)]
    if rating:
        filtered = filtered[filtered['IMDB_Rating'] >= rating]
    recommendations = []
    for _, row in filtered.iterrows():
        if pd.isna(row['Overview']):
            continue
        polarity = TextBlob(row['Overview']).sentiment.polarity
        if (mood and ((TextBlob(mood).sentiment.polarity < 0 and polarity > 0) or polarity >= 0)) or not mood:
            recommendations.append((row['Series_Title'], row['Genre'], row['IMDB_Rating'], polarity, row['Overview']))
        if len(recommendations) >= top_n:
            break
    return recommendations

def random_recommendations(top_n=5):
    sample = movies_df.sample(top_n)
    results = []
    for _, row in sample.iterrows():
        polarity = TextBlob(row['Overview']).sentiment.polarity if not pd.isna(row['Overview']) else 0
        results.append((row['Series_Title'], row['Genre'], row['IMDB_Rating'], polarity, row['Overview']))
    return results

def display(recs, mode="AI"):
    print(Fore.YELLOW + f"\n🎬 {mode} Movie Recommendations:")
    for idx, (title, genre, rating, polarity, overview) in enumerate(recs, 1):
        sentiment = Fore.GREEN + "Positive 😊" if polarity > 0 else Fore.RED + "Negative 😞" if polarity < 0 else Fore.CYAN + "Neutral 😐"
        print(Fore.CYAN + f"{idx}. 🎥 {title}" + Fore.WHITE + f" | Genre: {genre} | IMDB: {rating} | Sentiment: {sentiment}\n" + Fore.MAGENTA + f"   Overview: {overview}\n")

def processing_animation():
    for _ in range(3):
        print(Fore.YELLOW + ".", end="", flush=True)
        time.sleep(0.5)

def handle_ai(name):
    print(Fore.BLUE + "\n🔍 Let's find the perfect movie for you!\n")
    print(Fore.GREEN + "Available Genres:", end=" ")
    for idx, genre in enumerate(genres, 1):
        print(Fore.CYAN + f"{idx}. {genre}", end="  ")
    print()
    while True:
        genre_input = input(Fore.YELLOW + "Enter genre number or name: ").strip()
        if genre_input.isdigit() and 1 <= int(genre_input) <= len(genres):
            genre = genres[int(genre_input) - 1]
            break
        elif genre_input.title() in genres:
            genre = genre_input.title()
            break
        print(Fore.RED + "Invalid input. Try again.\n")
    mood = input(Fore.YELLOW + "How do you feel today? (Describe your mood): ").strip()
    print(Fore.BLUE + "\nAnalysing mood", end="", flush=True)
    processing_animation()
    polarity = TextBlob(mood).sentiment.polarity
    mood_desc = Fore.GREEN + "positive 😊" if polarity > 0 else Fore.RED + "negative 😞" if polarity < 0 else Fore.CYAN + "neutral 😐"
    print(f"\n{Fore.GREEN}Your mood is {mood_desc}{Fore.GREEN} (polarity: {polarity:.2f}).\n")
    while True:
        rating_input = input(Fore.YELLOW + "Enter minimum IMDB rating (7.6-9.3) or 'skip': ").strip()
        if rating_input.lower() == 'skip':
            rating = None
            break
        try:
            rating = float(rating_input)
            if 7.6 <= rating <= 9.3:
                break
            print(Fore.RED + "Rating out of range. Try again.\n")
        except ValueError:
            print(Fore.RED + "Invalid input. Try again.\n")
    print(Fore.BLUE + f"\nFinding movies for {name}", end="", flush=True)
    processing_animation()
    recs = ai_recommendations(genre=genre, mood=mood, rating=rating, top_n=5)
    if not recs:
        print(Fore.RED + "No suitable movie recommendations found.\n")
    else:
        display(recs, "AI")
    while True:
        action = input(Fore.YELLOW + "\nWould you like more recommendations? (yes/no): ").strip().lower()
        if action == 'no':
            print(Fore.GREEN + f"\nEnjoy your movie picks, {name}! 🎬🍿\n")
            break
        elif action == 'yes':
            recs = ai_recommendations(genre=genre, mood=mood, rating=rating, top_n=5)
            if not recs:
                print(Fore.RED + "No suitable movie recommendations found.\n")
            else:
                display(recs, "AI")
        else:
            print(Fore.RED + "Invalid choice. Try again.\n")

def handle_random(name):
    print(Fore.MAGENTA + f"\n🎲 Giving you random picks, {name}!")
    recs = random_recommendations(top_n=5)
    display(recs, "Random")

def main():
    print(Fore.BLUE + "🎥 Welcome to your personal movie recommendation assistant! 🎥\n")
    name = input(Fore.YELLOW + "What's your name? ").strip()
    print(Fore.GREEN + f"\nGreat to meet you, {name}!\n")
    while True:
        mode = input(Fore.YELLOW + "Choose recommendation type - 'AI' or 'random': ").strip().lower()
        if mode == 'ai':
            handle_ai(name)
            break
        elif mode == 'random':
            handle_random(name)
            break
        else:
            print(Fore.RED + "Invalid choice. Try again.\n")

if __name__ == "__main__":
    main()