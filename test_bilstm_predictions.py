import pickle
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = keras.models.load_model('models/ner_bilstm/bilstm_model.h5')
print("✓ Model loaded successfully!")

# Load vocabularies
with open('models/ner_bilstm/vocabularies.pkl', 'rb') as f:
    vocab = pickle.load(f)

word2idx = vocab['word2idx']
idx2label = vocab['idx2label']
max_seq_length = vocab['max_seq_length']

# Test sentence
test_sentence = "This Agreement is entered into on 2024-01-15 between Microsoft Corporation and Apple Inc with payment of $500,000"

# Tokenize
words = test_sentence.split()
word_indices = [word2idx.get(word, word2idx['<UNK>']) for word in words]

# Pad
X = pad_sequences([word_indices], maxlen=max_seq_length, padding='post', value=word2idx['<PAD>'])

# Predict
predictions = model.predict(X, verbose=0)

# Decode
print("\n" + "="*60)
print("PREDICTION TEST:")
print("="*60)
print(f"\nInput: {test_sentence}\n")
print("Entities found:")

for i, word in enumerate(words):
    label_idx = np.argmax(predictions[0][i])
    label = idx2label[label_idx]
    if label != 'O':
        print(f"  {word:20s} → {label}")

print("\n✓ Model is working!")