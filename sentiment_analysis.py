"""
Customer Feedback Sentiment Analysis Project
Analyzes 1000+ customer reviews with sentiment classification and visualization
"""

import pandas as pd
import numpy as np
import re
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================
# STEP 1: GENERATE SAMPLE DATASET
# ============================================

def generate_sample_data(n=1200):
    """Generate realistic customer feedback data"""
    
    products = ['Laptop', 'Smartphone', 'Headphones', 'Tablet', 'Smartwatch']
    
    positive_reviews = [
        "Excellent product! Highly recommend.",
        "Amazing quality and fast delivery.",
        "Love it! Best purchase ever.",
        "Great value for money. Very satisfied.",
        "Outstanding performance. Exceeded expectations.",
        "Fantastic! Will buy again.",
        "Perfect! Exactly what I needed.",
        "Superb quality and great customer service.",
        "Incredible product. Worth every penny.",
        "Awesome! Five stars all the way."
    ]
    
    negative_reviews = [
        "Terrible quality. Very disappointed.",
        "Poor customer service. Will not buy again.",
        "Product arrived damaged. Unsatisfied.",
        "Not worth the money. Regret buying.",
        "Horrible experience. Would not recommend.",
        "Defective product. Requesting refund.",
        "Worst purchase ever. Complete waste.",
        "Very poor quality. Broke after one week.",
        "Disappointing. Does not match description.",
        "Bad product. Customer service unhelpful."
    ]
    
    neutral_reviews = [
        "It's okay. Nothing special.",
        "Average product. Does the job.",
        "Decent quality for the price.",
        "It works fine. No complaints.",
        "Standard product. As expected.",
        "Fair quality. Could be better.",
        "Acceptable. Meets basic requirements.",
        "Normal experience. Nothing remarkable.",
        "It's alright. Not great, not terrible.",
        "Moderate quality. Average performance."
    ]
    
    data = []
    for i in range(n):
        sentiment_choice = np.random.choice(['positive', 'negative', 'neutral'], 
                                           p=[0.45, 0.30, 0.25])
        
        if sentiment_choice == 'positive':
            review = np.random.choice(positive_reviews)
        elif sentiment_choice == 'negative':
            review = np.random.choice(negative_reviews)
        else:
            review = np.random.choice(neutral_reviews)
        
        data.append({
            'customer_id': f'CUST{1000 + i}',
            'product': np.random.choice(products),
            'rating': np.random.randint(1, 6),
            'review': review,
            'date': pd.Timestamp('2024-01-01') + pd.Timedelta(days=np.random.randint(0, 365))
        })
    
    df = pd.DataFrame(data)
    
    # Add some missing values and duplicates for cleaning demonstration
    df.loc[np.random.choice(df.index, 20), 'review'] = np.nan
    df = pd.concat([df, df.sample(15)], ignore_index=True)
    
    return df

# ============================================
# STEP 2: DATA CLEANING & PREPROCESSING
# ============================================

def clean_text(text):
    """Clean and preprocess text data"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(df):
    """Clean and preprocess the dataset"""
    print("=" * 50)
    print("DATA CLEANING & PREPROCESSING")
    print("=" * 50)
    
    print(f"\n1. Initial Dataset Shape: {df.shape}")
    print(f"   Missing Values:\n{df.isnull().sum()}")
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"\n2. Removed Duplicates: {initial_rows - len(df)} rows")
    
    # Handle missing values
    df = df.dropna(subset=['review'])
    print(f"3. Removed Missing Reviews: {initial_rows - len(df)} rows")
    
    # Clean text
    df['cleaned_review'] = df['review'].apply(clean_text)
    df = df[df['cleaned_review'].str.len() > 0]
    
    print(f"\n4. Final Dataset Shape: {df.shape}")
    print("   Data Cleaning Complete ✓")
    
    return df

# ============================================
# STEP 3: SENTIMENT ANALYSIS
# ============================================

def get_sentiment(text):
    """Classify sentiment using TextBlob"""
    if not text:
        return 'neutral'
    
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    if polarity > 0.1:
        return 'positive'
    elif polarity < -0.1:
        return 'negative'
    else:
        return 'neutral'

def get_polarity_score(text):
    """Get numerical polarity score"""
    if not text:
        return 0
    return TextBlob(text).sentiment.polarity

def perform_sentiment_analysis(df):
    """Perform sentiment classification"""
    print("\n" + "=" * 50)
    print("SENTIMENT ANALYSIS")
    print("=" * 50)
    
    df['sentiment'] = df['cleaned_review'].apply(get_sentiment)
    df['polarity_score'] = df['cleaned_review'].apply(get_polarity_score)
    
    print("\nSentiment Distribution:")
    print(df['sentiment'].value_counts())
    print(f"\nSentiment Percentages:")
    print(df['sentiment'].value_counts(normalize=True) * 100)
    
    return df

# ============================================
# STEP 4: ANALYSIS & INSIGHTS
# ============================================

def generate_insights(df):
    """Generate business insights from the data"""
    print("\n" + "=" * 50)
    print("KEY INSIGHTS & FINDINGS")
    print("=" * 50)
    
    # Overall sentiment
    total = len(df)
    positive_pct = (df['sentiment'] == 'positive').sum() / total * 100
    negative_pct = (df['sentiment'] == 'negative').sum() / total * 100
    
    print(f"\n1. OVERALL SENTIMENT:")
    print(f"   ✓ {positive_pct:.1f}% Positive Feedback")
    print(f"   ✗ {negative_pct:.1f}% Negative Feedback")
    
    # Product-wise analysis
    print(f"\n2. PRODUCT-WISE ANALYSIS:")
    product_sentiment = df.groupby(['product', 'sentiment']).size().unstack(fill_value=0)
    product_sentiment['negative_pct'] = (product_sentiment['negative'] / 
                                         product_sentiment.sum(axis=1) * 100)
    worst_product = product_sentiment['negative_pct'].idxmax()
    print(f"   ⚠ Highest Negative Feedback: {worst_product} "
          f"({product_sentiment.loc[worst_product, 'negative_pct']:.1f}%)")
    
    # Rating correlation
    print(f"\n3. RATING vs SENTIMENT:")
    avg_rating_by_sentiment = df.groupby('sentiment')['rating'].mean()
    print(f"   Positive Reviews Avg Rating: {avg_rating_by_sentiment['positive']:.2f}")
    print(f"   Negative Reviews Avg Rating: {avg_rating_by_sentiment['negative']:.2f}")
    
    # Time trend
    df['month'] = df['date'].dt.to_period('M')
    monthly_sentiment = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
    
    print(f"\n4. RECOMMENDATIONS:")
    print(f"   • Focus quality improvement on {worst_product}")
    print(f"   • Investigate negative feedback patterns")
    print(f"   • Enhance customer service for low-rated products")
    
    return df

# ============================================
# STEP 5: VISUALIZATIONS
# ============================================

def create_visualizations(df):
    """Create comprehensive visualizations"""
    print("\n" + "=" * 50)
    print("GENERATING VISUALIZATIONS")
    print("=" * 50)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Customer Feedback Sentiment Analysis Dashboard', 
                 fontsize=16, fontweight='bold')
    
    # 1. Sentiment Distribution
    sentiment_counts = df['sentiment'].value_counts()
    colors = ['#2ecc71', '#e74c3c', '#95a5a6']
    axes[0, 0].pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
    axes[0, 0].set_title('Sentiment Distribution', fontweight='bold')
    
    # 2. Sentiment by Product
    product_sentiment = df.groupby(['product', 'sentiment']).size().unstack(fill_value=0)
    product_sentiment.plot(kind='bar', ax=axes[0, 1], color=colors, stacked=True)
    axes[0, 1].set_title('Sentiment by Product', fontweight='bold')
    axes[0, 1].set_xlabel('Product')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].legend(title='Sentiment')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Rating Distribution
    df['rating'].value_counts().sort_index().plot(kind='bar', ax=axes[0, 2], 
                                                   color='#3498db')
    axes[0, 2].set_title('Rating Distribution', fontweight='bold')
    axes[0, 2].set_xlabel('Rating')
    axes[0, 2].set_ylabel('Count')
    axes[0, 2].tick_params(axis='x', rotation=0)
    
    # 4. Polarity Score Distribution
    axes[1, 0].hist(df['polarity_score'], bins=30, color='#9b59b6', edgecolor='black')
    axes[1, 0].set_title('Polarity Score Distribution', fontweight='bold')
    axes[1, 0].set_xlabel('Polarity Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
    
    # 5. Sentiment Trend Over Time
    df['month'] = df['date'].dt.to_period('M')
    monthly = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
    monthly.plot(ax=axes[1, 1], marker='o', color=colors)
    axes[1, 1].set_title('Sentiment Trend Over Time', fontweight='bold')
    axes[1, 1].set_xlabel('Month')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].legend(title='Sentiment')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 6. Word Cloud for Negative Reviews
    negative_text = ' '.join(df[df['sentiment'] == 'negative']['cleaned_review'])
    if negative_text:
        wordcloud = WordCloud(width=400, height=300, background_color='white',
                            colormap='Reds').generate(negative_text)
        axes[1, 2].imshow(wordcloud, interpolation='bilinear')
        axes[1, 2].set_title('Negative Feedback Word Cloud', fontweight='bold')
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('sentiment_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualizations saved as 'sentiment_analysis_dashboard.png'")
    plt.show()

# ============================================
# STEP 6: EXPORT FOR POWER BI
# ============================================

def export_for_powerbi(df):
    """Export cleaned data for Power BI"""
    export_df = df[['customer_id', 'product', 'rating', 'review', 
                    'sentiment', 'polarity_score', 'date']]
    export_df.to_csv('customer_feedback_analyzed.csv', index=False)
    print("\n✓ Data exported to 'customer_feedback_analyzed.csv' for Power BI")
    
    # Create summary statistics file
    summary = pd.DataFrame({
        'Metric': ['Total Reviews', 'Positive %', 'Negative %', 'Neutral %', 
                   'Avg Rating', 'Date Range'],
        'Value': [
            len(df),
            f"{(df['sentiment'] == 'positive').sum() / len(df) * 100:.1f}%",
            f"{(df['sentiment'] == 'negative').sum() / len(df) * 100:.1f}%",
            f"{(df['sentiment'] == 'neutral').sum() / len(df) * 100:.1f}%",
            f"{df['rating'].mean():.2f}",
            f"{df['date'].min().date()} to {df['date'].max().date()}"
        ]
    })
    summary.to_csv('summary_statistics.csv', index=False)
    print("✓ Summary statistics saved to 'summary_statistics.csv'")

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution function"""
    print("\n" + "=" * 50)
    print("CUSTOMER FEEDBACK SENTIMENT ANALYSIS")
    print("=" * 50)
    
    # Generate data
    print("\nGenerating sample dataset...")
    df = generate_sample_data(1200)
    
    # Clean and preprocess
    df = preprocess_data(df)
    
    # Perform sentiment analysis
    df = perform_sentiment_analysis(df)
    
    # Generate insights
    df = generate_insights(df)
    
    # Create visualizations
    create_visualizations(df)
    
    # Export for Power BI
    export_for_powerbi(df)
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETE!")
    print("=" * 50)
    print("\nNext Steps:")
    print("1. Import 'customer_feedback_analyzed.csv' into Power BI")
    print("2. Create interactive dashboards with filters")
    print("3. Use insights to drive business decisions")
    print("\n✓ Project completed successfully!")

if __name__ == "__main__":
    main()