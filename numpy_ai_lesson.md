# Module 3 Lesson Plan: "The Number Wizard - NumPy for AI Magic"
## Essential Array Skills for High School Data Scientists

**Duration:** 40 minutes  
**Students:** High School (Ages 14-18)  
**Prerequisites:** Basic Python, Module 1 (matplotlib), Module 2 (pandas)  
**Tools:** Google Colab (or Jupyter Notebook)

---

## Opening Hook (3 minutes)

### Teacher Script:
"Alright everyone, imagine you're at a concert with 50,000 people, and you want to calculate something about the entire crowd - like the average age, or how many people are wearing red shirts. 

Now, you COULD walk around with a calculator, ask each person individually, write down their answer on paper, then calculate everything by hand. That would take you... oh, about 3 weeks.

OR... you could use NumPy - Python's supercharged calculator that can do math on THOUSANDS of numbers at once, in milliseconds.

Here's the mind-blowing part: When Spotify analyzes the audio features of millions of songs, when Netflix calculates recommendations for millions of users, when TikTok processes billions of videos - they're all using NumPy under the hood.

Today, you're going to learn to think in arrays instead of individual numbers. You'll discover why NumPy is the secret weapon that makes AI possible, and by the end of this lesson, you'll be performing calculations on thousands of data points as easily as adding 2 + 3.

Ready to become number wizards? Let's unlock the power of NumPy!"

---

## Section 1: Arrays vs Lists - The Speed Demon Difference (8 minutes)

### Teacher Script:
"First, let's understand why NumPy exists. Python lists are great, but they're like riding a bicycle when you need a race car. Let me show you something that will blow your mind!"

```python
import numpy as np
import time
import matplotlib.pyplot as plt

print("🏎️ THE GREAT SPEED SHOWDOWN: Lists vs NumPy Arrays")
print("=" * 60)

# Create test data - like having test scores for 1 million students
print("Creating 1 million numbers to test...")
python_list = list(range(1000000))
numpy_array = np.array(python_list)

print(f"Python list: {len(python_list):,} numbers")
print(f"NumPy array: {len(numpy_array):,} numbers")

# Test 1: Adding 10 to every number (like curve bonus points)
print(f"\n🧮 CHALLENGE 1: Add 10 to every number")

# Python list method (the slow way)
start_time = time.time()
list_result = [x + 10 for x in python_list]
list_time = time.time() - start_time

# NumPy method (the fast way)
start_time = time.time()
array_result = numpy_array + 10
numpy_time = time.time() - start_time

print(f"Python list time: {list_time:.4f} seconds")
print(f"NumPy array time: {numpy_time:.4f} seconds")
print(f"NumPy is {list_time/numpy_time:.0f}x FASTER! 🚀")
```

### Interactive Moment:
**Teacher:** "Everyone run this code and look at the speed difference. Turn to someone next to you and tell them how many times faster NumPy is. What do you think makes it so much faster?"

*[Give students 1 minute to discuss]*

**Teacher:** "The reason NumPy is so fast is that it's written in C (a super-fast programming language) and it processes all numbers at once instead of one by one. It's like the difference between washing dishes one at a time versus having a dishwasher!"

### Array Creation - Your Number Factories:
```python
print(f"\n🏭 ARRAY CREATION FACTORIES")
print("-" * 35)

# Method 1: From a Python list
grades = np.array([85, 92, 78, 96, 88])
print(f"From list: {grades}")
print(f"Data type: {grades.dtype}")

# Method 2: Create ranges (like range() but better)
student_ids = np.arange(1, 11)  # Student IDs 1-10
print(f"Student IDs: {student_ids}")

test_scores = np.arange(70, 101, 5)  # Scores from 70-100, step by 5
print(f"Possible scores: {test_scores}")

# Method 3: Create arrays of zeros and ones
attendance = np.zeros(30)  # 30 students, all absent initially
print(f"Initial attendance (30 students): {attendance[:10]}...")  # Show first 10

perfect_scores = np.ones(5) * 100  # 5 students with perfect scores
print(f"Perfect scores: {perfect_scores}")

# Method 4: Random data (super useful for AI!)
np.random.seed(42)  # For consistent results
random_scores = np.random.randint(60, 101, 20)  # 20 random scores 60-100
print(f"Random test scores: {random_scores}")

# Method 5: Even spacing (great for plotting)
time_points = np.linspace(0, 10, 11)  # 11 points from 0 to 10
print(f"Time points: {time_points}")
```

### Teacher Explanation:
**Teacher:** "These are your number factories! Each method creates arrays for different purposes:
- `np.array()`: Convert existing data
- `np.arange()`: Create sequences (like range but better)
- `np.zeros()` and `np.ones()`: Create arrays filled with specific values
- `np.random.randint()`: Create test data for AI experiments
- `np.linspace()`: Create evenly spaced points for smooth curves

In AI, we use these ALL THE TIME to create training data, initialize model parameters, and generate test cases!"

### Array Properties - Know Your Data:
```python
print(f"\n📏 GETTING TO KNOW YOUR ARRAYS")
print("-" * 40)

# Create a 2D array (like a grade sheet with multiple tests)
grade_sheet = np.array([
    [85, 92, 78, 96],  # Student 1's grades
    [88, 85, 91, 89],  # Student 2's grades  
    [92, 94, 87, 95],  # Student 3's grades
    [76, 82, 85, 79]   # Student 4's grades
])

print("Grade sheet (4 students × 4 tests):")
print(grade_sheet)

print(f"\nArray properties:")
print(f"Shape: {grade_sheet.shape} (rows, columns)")
print(f"Size: {grade_sheet.size} total elements")
print(f"Dimensions: {grade_sheet.ndim}D array")
print(f"Data type: {grade_sheet.dtype}")

# Array statistics (the power of NumPy!)
print(f"\nInstant statistics across ALL grades:")
print(f"Average grade: {grade_sheet.mean():.1f}")
print(f"Highest grade: {grade_sheet.max()}")
print(f"Lowest grade: {grade_sheet.min()}")
print(f"Standard deviation: {grade_sheet.std():.1f}")

print(f"\nStatistics by student (across rows):")
student_averages = grade_sheet.mean(axis=1)
print(f"Student averages: {student_averages}")

print(f"\nStatistics by test (down columns):")
test_averages = grade_sheet.mean(axis=0)
print(f"Test averages: {test_averages}")
```

**Teacher:** "This is where NumPy gets REALLY powerful! Notice how we can get statistics across the entire array, or along specific directions using `axis`. This is exactly how AI calculates things like the average pixel brightness in images, or the mean audio frequency in songs!"

---

## Section 2: Array Operations - Mathematical Magic (10 minutes)

### Teacher Script:
"Now for the real magic! With regular Python lists, if you want to add 10 to every number, you need a loop. With NumPy, you just say 'add 10' and it happens to ALL numbers at once. This is called 'vectorization' and it's what makes AI possible!"

### Element-wise Operations:
```python
print("⚡ VECTORIZED OPERATIONS - The AI Superpower!")
print("=" * 55)

# Create test data - like analyzing song audio features
song_energy = np.array([0.8, 0.6, 0.9, 0.4, 0.7])
song_danceability = np.array([0.9, 0.5, 0.8, 0.3, 0.6])
song_popularity = np.array([85, 72, 92, 58, 78])

print(f"Song energy: {song_energy}")
print(f"Song danceability: {song_danceability}")
print(f"Song popularity: {song_popularity}")

# Mathematical operations on entire arrays at once!
print(f"\n🔢 MATH ON ENTIRE ARRAYS:")

# Scale popularity to 0-1 range (common in AI)
popularity_scaled = song_popularity / 100
print(f"Popularity scaled (÷100): {popularity_scaled}")

# Boost all energy scores by 10%
energy_boosted = song_energy * 1.1
print(f"Energy boosted (+10%): {energy_boosted}")

# Create a combined "hit potential" score
hit_potential = (song_energy * 0.4 + song_danceability * 0.6) * popularity_scaled
print(f"Hit potential score: {hit_potential}")

# Array-to-array operations
energy_dance_combo = song_energy + song_danceability
print(f"Energy + Danceability: {energy_dance_combo}")

difference = song_energy - song_danceability  
print(f"Energy - Danceability: {difference}")

# Boolean operations (super useful for filtering!)
high_energy_songs = song_energy > 0.7
print(f"High energy songs (>0.7): {high_energy_songs}")
print(f"Songs that are high energy: {song_energy[high_energy_songs]}")
```

### Teacher Explanation:
**Teacher:** "This is INCREDIBLE! Look what just happened:
- We did math on 5 numbers at once with a single operation
- We combined arrays with mathematical formulas
- We created boolean filters to find songs that meet criteria

This is exactly how Spotify's AI works! It processes millions of songs simultaneously, calculating complex features and filtering for recommendations. What would take hours with regular Python happens in milliseconds with NumPy!"

### Advanced Array Operations:
```python
print(f"\n🧙 ADVANCED NUMPY WIZARDRY")
print("-" * 35)

# Create a dataset of student test scores across multiple subjects
np.random.seed(42)
math_scores = np.random.normal(78, 12, 100)  # 100 students, mean=78, std=12
science_scores = np.random.normal(82, 10, 100)  # 100 students, mean=82, std=10
english_scores = np.random.normal(85, 8, 100)   # 100 students, mean=85, std=8

# Clip scores to realistic range (0-100)
math_scores = np.clip(math_scores, 0, 100)
science_scores = np.clip(science_scores, 0, 100)
english_scores = np.clip(english_scores, 0, 100)

print(f"Math scores (first 10): {math_scores[:10].round(1)}")
print(f"Science scores (first 10): {science_scores[:10].round(1)}")

# Statistical operations
print(f"\n📊 INSTANT STATISTICS FOR 100 STUDENTS:")
print(f"Math - Mean: {math_scores.mean():.1f}, Std: {math_scores.std():.1f}")
print(f"Science - Mean: {science_scores.mean():.1f}, Std: {science_scores.std():.1f}")
print(f"English - Mean: {english_scores.mean():.1f}, Std: {english_scores.std():.1f}")

# Advanced operations
print(f"\n🎯 ADVANCED ANALYSIS:")

# Find students excelling in all subjects
all_scores = np.column_stack([math_scores, science_scores, english_scores])
print(f"Combined scores shape: {all_scores.shape}")

# Calculate GPA for each student
student_gpas = all_scores.mean(axis=1)
print(f"Student GPAs (first 10): {student_gpas[:10].round(2)}")

# Find top performers
top_10_percent = np.percentile(student_gpas, 90)
top_students = student_gpas >= top_10_percent
print(f"GPA cutoff for top 10%: {top_10_percent:.2f}")
print(f"Number of top students: {np.sum(top_students)}")

# Find students struggling in math but strong in english
struggling_math = math_scores < 70
strong_english = english_scores > 90
interesting_students = struggling_math & strong_english
print(f"Students weak in math but strong in English: {np.sum(interesting_students)}")
```

### Interactive Challenge:
**Teacher:** "Now your turn! Everyone create an array of 10 random numbers between 1 and 100, then:
1. Find numbers greater than 50
2. Add 25 to all numbers
3. Calculate the mean

You have 2 minutes - work with a partner!"

*[Give students time to practice]*

```python
# Solution example
print(f"\n🎯 STUDENT CHALLENGE SOLUTION:")
random_nums = np.random.randint(1, 101, 10)
print(f"Random numbers: {random_nums}")
print(f"Numbers > 50: {random_nums[random_nums > 50]}")
print(f"All numbers + 25: {random_nums + 25}")
print(f"Mean: {random_nums.mean():.1f}")
```

---

## Section 3: Array Indexing & Slicing - Precision Data Surgery (8 minutes)

### Teacher Script:
"Now let's learn to be surgical with our data! Sometimes you need specific pieces of an array - like getting the first 5 students' scores, or every other measurement. This is called indexing and slicing, and it's like having a GPS for your data!"

### 1D Array Indexing:
```python
print("🎯 ARRAY INDEXING - GPS for Your Data!")
print("=" * 45)

# Create student test scores
test_scores = np.array([85, 92, 78, 96, 88, 73, 91, 84, 79, 87])
print(f"Test scores: {test_scores}")
print(f"Positions:   {list(range(len(test_scores)))}")

# Basic indexing (just like lists, but faster!)
print(f"\nFirst student score: {test_scores[0]}")
print(f"Last student score: {test_scores[-1]}")  
print(f"Third student score: {test_scores[2]}")

# Slicing - get ranges of data
print(f"\nFirst 5 scores: {test_scores[:5]}")
print(f"Last 3 scores: {test_scores[-3:]}")
print(f"Middle scores (positions 3-7): {test_scores[3:8]}")
print(f"Every other score: {test_scores[::2]}")

# Boolean indexing - super powerful for data analysis!
high_scores = test_scores >= 85
print(f"\nHigh scores (≥85): {high_scores}")
print(f"Actual high scores: {test_scores[high_scores]}")
print(f"Students with high scores: {np.where(high_scores)[0] + 1}")  # +1 for student numbers

# Multiple conditions
excellent_scores = (test_scores >= 90) & (test_scores <= 100)
print(f"Excellent scores (90-100): {test_scores[excellent_scores]}")
```

### 2D Array Magic:
```python
print(f"\n🏢 2D ARRAYS - Like Excel Spreadsheets!")
print("-" * 45)

# Create gradebook: 5 students × 4 tests
gradebook = np.array([
    [85, 92, 78, 96],  # Student 1
    [88, 85, 91, 89],  # Student 2
    [92, 94, 87, 95],  # Student 3
    [76, 82, 85, 79],  # Student 4
    [91, 89, 93, 88]   # Student 5
])

print("Gradebook (5 students × 4 tests):")
print(gradebook)

# Row and column access
print(f"\nStudent 1's all scores: {gradebook[0]}")  # First row
print(f"Student 3's all scores: {gradebook[2]}")    # Third row
print(f"Test 1 all students: {gradebook[:, 0]}")    # First column
print(f"Test 4 all students: {gradebook[:, 3]}")    # Last column

# Specific cell access
print(f"\nStudent 2, Test 3 score: {gradebook[1, 2]}")  # Row 1, Column 2

# Slicing in 2D
print(f"First 3 students, first 2 tests:")
print(gradebook[:3, :2])

print(f"Last 2 students, last 2 tests:")
print(gradebook[-2:, -2:])

# Statistical operations by row/column
print(f"\nEach student's average: {gradebook.mean(axis=1).round(1)}")
print(f"Each test's average: {gradebook.mean(axis=0).round(1)}")

# Find best performance
best_student_idx = np.argmax(gradebook.mean(axis=1))
best_test_idx = np.argmax(gradebook.mean(axis=0))
print(f"Best student overall: Student {best_student_idx + 1}")
print(f"Easiest test: Test {best_test_idx + 1}")
```

### Teacher Explanation:
**Teacher:** "This indexing system is EXACTLY what AI uses to process data! When you have:
- **Images**: Arrays of pixel values, slicing to get specific regions
- **Audio**: Arrays of sound waves, slicing to get specific time periods  
- **Text**: Arrays of word embeddings, slicing to get sentence parts
- **Music**: Arrays of audio features, slicing to get choruses vs verses

You're learning the fundamental skill of data manipulation that powers all AI systems!"

### Advanced Indexing Tricks:
```python
print(f"\n🎩 ADVANCED INDEXING MAGIC")
print("-" * 35)

# Create music streaming data simulation
song_names = np.array(['Song_A', 'Song_B', 'Song_C', 'Song_D', 'Song_E'])
play_counts = np.array([1250, 890, 2100, 450, 1680])
ratings = np.array([4.2, 3.8, 4.7, 3.1, 4.4])

print(f"Songs: {song_names}")
print(f"Play counts: {play_counts}")
print(f"Ratings: {ratings}")

# Fancy indexing - get multiple specific positions
popular_indices = [0, 2, 4]  # Get songs A, C, E
print(f"Popular songs: {song_names[popular_indices]}")
print(f"Their play counts: {play_counts[popular_indices]}")

# Sort by play count (like trending charts!)
sorted_indices = np.argsort(play_counts)[::-1]  # Descending order
print(f"\nTrending chart order:")
for i, idx in enumerate(sorted_indices, 1):
    print(f"{i}. {song_names[idx]} - {play_counts[idx]} plays")

# Complex filtering
hit_songs = (play_counts > 1000) & (ratings > 4.0)
print(f"\nHit songs (>1000 plays AND >4.0 rating):")
print(f"Songs: {song_names[hit_songs]}")
print(f"Stats: {play_counts[hit_songs]} plays, {ratings[hit_songs]} stars")

# Replace/modify data
play_counts_copy = play_counts.copy()
play_counts_copy[play_counts_copy < 1000] *= 1.5  # Boost unpopular songs
print(f"After boosting unpopular songs: {play_counts_copy}")
```

**Teacher:** "These advanced indexing techniques are the secret sauce of data science! You can sort, filter, and transform massive datasets with just a few lines of code. This is exactly how streaming platforms create personalized playlists and recommendations!"

---

## Section 4: NumPy + AI Connection - Real Power (8 minutes)

### Teacher Script:
"Now let's see how everything you've learned connects to real AI! Every AI system you've ever used - from Siri to Snapchat filters to Netflix recommendations - uses NumPy arrays to process information. Let me show you some actual AI techniques!"

### Feature Engineering for AI:
```python
print("🤖 NUMPY + AI - Where the Magic Happens!")
print("=" * 50)

# Simulate real music data for AI training
np.random.seed(42)
n_songs = 1000

# Generate realistic music features
danceability = np.random.beta(2, 2, n_songs)  # Skewed toward moderate values
energy = np.random.beta(2, 2, n_songs)
valence = np.random.beta(2, 2, n_songs)  # Happiness
tempo = np.random.normal(120, 30, n_songs)
loudness = np.random.normal(-8, 4, n_songs)

# Clip to realistic ranges
tempo = np.clip(tempo, 60, 200)
loudness = np.clip(loudness, -25, 0)

print(f"Generated {n_songs} songs with features:")
print(f"Danceability range: {danceability.min():.2f} - {danceability.max():.2f}")
print(f"Energy range: {energy.min():.2f} - {energy.max():.2f}")
print(f"Tempo range: {tempo.min():.0f} - {tempo.max():.0f} BPM")

# Create feature matrix (what AI actually uses!)
features = np.column_stack([danceability, energy, valence, tempo, loudness])
print(f"\nAI feature matrix shape: {features.shape}")
print(f"First 5 songs features:")
print(features[:5].round(3))

# AI Feature Engineering - create new features
print(f"\n🔬 AI FEATURE ENGINEERING:")

# Feature 1: Energy-Dance combination
energy_dance = (energy * 0.6 + danceability * 0.4)
print(f"Energy-Dance combo: {energy_dance[:5].round(3)}")

# Feature 2: Normalized tempo (common AI technique)
tempo_normalized = (tempo - tempo.mean()) / tempo.std()
print(f"Normalized tempo: {tempo_normalized[:5].round(3)}")

# Feature 3: Binary features (very common in AI)
high_energy = (energy > np.percentile(energy, 75)).astype(int)
print(f"High energy songs (binary): {high_energy[:10]}")

# Create target variable (what we want to predict)
# Simulate popularity based on features + randomness
popularity = (
    danceability * 30 +
    energy * 25 + 
    valence * 20 +
    np.random.normal(0, 15, n_songs)
)
popularity = np.clip(popularity, 0, 100)
is_hit = (popularity > 70).astype(int)

print(f"\nTarget variables created:")
print(f"Popularity distribution: {popularity.min():.1f} - {popularity.max():.1f}")
print(f"Hit songs ({np.sum(is_hit)}/{n_songs}): {np.sum(is_hit)/n_songs*100:.1f}%")
```

### AI Data Preprocessing:
```python
print(f"\n🔄 AI DATA PREPROCESSING - Getting Data AI-Ready")
print("-" * 55)

# Step 1: Handle missing data (simulate some missing values)
features_with_missing = features.copy()
missing_indices = np.random.choice(features.size, size=50, replace=False)
features_with_missing.flat[missing_indices] = np.nan

print(f"Created {np.sum(np.isnan(features_with_missing))} missing values")

# Fill missing values with mean (common AI technique)
for col in range(features_with_missing.shape[1]):
    column_data = features_with_missing[:, col]
    mean_value = np.nanmean(column_data)
    features_with_missing[np.isnan(column_data), col] = mean_value

print(f"Missing values after filling: {np.sum(np.isnan(features_with_missing))}")

# Step 2: Feature scaling (VERY important for AI!)
print(f"\nFeature scaling (standardization):")
print("Before scaling - feature ranges:")
for i, name in enumerate(['Danceability', 'Energy', 'Valence', 'Tempo', 'Loudness']):
    col_data = features[:, i]
    print(f"{name}: {col_data.min():.2f} to {col_data.max():.2f}")

# Standardize features (mean=0, std=1)
features_scaled = (features - features.mean(axis=0)) / features.std(axis=0)

print(f"\nAfter scaling - feature ranges:")
for i, name in enumerate(['Danceability', 'Energy', 'Valence', 'Tempo', 'Loudness']):
    col_data = features_scaled[:, i]
    print(f"{name}: {col_data.min():.2f} to {col_data.max():.2f}")

print(f"\nWhy scaling matters:")
print("- AI algorithms work better when all features are similar scale")
print("- Prevents features with large values from dominating")
print("- Tempo (60-200) vs Danceability (0-1) - huge difference!")
print("- After scaling, all features are roughly -3 to +3")
```

### Array Manipulation for AI:
```python
print(f"\n🔀 ARRAY MANIPULATION - AI Data Preparation")
print("-" * 50)

# Train/Test split (fundamental AI concept)
n_train = int(0.8 * len(features))  # 80% for training
n_test = len(features) - n_train    # 20% for testing

# Shuffle data first (important for AI!)
shuffle_indices = np.random.permutation(len(features))
features_shuffled = features_scaled[shuffle_indices]
targets_shuffled = is_hit[shuffle_indices]

# Split into train and test
X_train = features_shuffled[:n_train]
X_test = features_shuffled[n_train:]
y_train = targets_shuffled[:n_train]
y_test = targets_shuffled[n_train:]

print(f"Training data: {X_train.shape} features, {len(y_train)} targets")
print(f"Testing data: {X_test.shape} features, {len(y_test)} targets")
print(f"Training hit rate: {y_train.mean()*100:.1f}%")
print(f"Testing hit rate: {y_test.mean()*100:.1f}%")

# Create batches for AI training (advanced concept)
batch_size = 32
n_batches = len(X_train) // batch_size

print(f"\nBatch processing setup:")
print(f"Batch size: {batch_size} songs per batch")
print(f"Number of batches: {n_batches}")

# Show first batch
first_batch_X = X_train[:batch_size]
first_batch_y = y_train[:batch_size]
print(f"First batch shape: {first_batch_X.shape}")
print(f"First batch targets: {first_batch_y[:10]}")  # First 10 targets
```

### Performance Analysis with NumPy:
```python
print(f"\n📊 AI PERFORMANCE ANALYSIS WITH NUMPY")
print("-" * 45)

# Simulate AI model predictions
np.random.seed(42)
predictions = np.random.random(len(y_test)) 
predictions = (predictions > 0.3).astype(int)  # Binary predictions

# Calculate AI metrics using NumPy
correct_predictions = (predictions == y_test)
accuracy = np.mean(correct_predictions)

# True positives, false positives, etc.
true_positives = np.sum((predictions == 1) & (y_test == 1))
false_positives = np.sum((predictions == 1) & (y_test == 0))
true_negatives = np.sum((predictions == 0) & (y_test == 0))
false_negatives = np.sum((predictions == 0) & (y_test == 1))

precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0

print(f"AI Model Performance:")
print(f"Accuracy: {accuracy*100:.1f}%")
print(f"Precision: {precision*100:.1f}%")
print(f"Recall: {recall*100:.1f}%")
print(f"Correct predictions: {np.sum(correct_predictions)}/{len(predictions)}")

# Error analysis
prediction_confidence = np.random.random(len(predictions))
high_confidence_errors = correct_predictions == False
high_conf_wrong = prediction_confidence[high_confidence_errors] > 0.8

print(f"\nError Analysis:")
print(f"High-confidence wrong predictions: {np.sum(high_conf_wrong)}")
print("These are songs the AI was very sure about but got wrong!")
```

**Teacher:** "This is EXACTLY how real AI systems work! You've just seen:
- Feature engineering and preprocessing
- Data scaling and normalization  
- Train/test splitting
- Batch processing for model training
- Performance evaluation and error analysis

Every AI company uses these exact NumPy techniques!"

---

## Section 5: Visualization + NumPy Integration (3 minutes)

### Teacher Script:
"Let's connect NumPy back to our visualization skills to see the full picture!"

```python
print("📊 NUMPY + MATPLOTLIB - The Perfect Team!")
print("=" * 50)

plt.figure(figsize=(15, 10))

# Plot 1: Feature distributions
plt.subplot(2, 3, 1)
plt.hist(danceability, bins=30, alpha=0.7, color='green')
plt.title('Danceability Distribution')
plt.xlabel('Danceability Score')

# Plot 2: Energy vs Danceability
plt.subplot(2, 3, 2)
plt.scatter(danceability, energy, alpha=0.5, c=popularity, cmap='viridis', s=20)
plt.colorbar(label='Popularity')
plt.title('Energy vs Danceability')
plt.xlabel('Danceability')
plt.ylabel('Energy')

# Plot 3: Tempo distribution
plt.subplot(2, 3, 3)
plt.hist(tempo, bins=30, alpha=0.7, color='red')
plt.title('Tempo Distribution')
plt.xlabel('Tempo (BPM)')

# Plot 4: Hit vs Non-hit comparison
plt.subplot(2, 3, 4)
hit_dance = danceability[is_hit == 1]
non_hit_dance = danceability[is_hit == 0]
plt