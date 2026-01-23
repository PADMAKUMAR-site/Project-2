"""
WEEK 2 - PART 2: BI-DIRECTIONAL LSTM NER MODEL
Train a deep learning model using Bi-Directional LSTM for NER
Using TensorFlow/Keras as specified in project requirements
"""

import os
import json
import numpy as np
import pickle
from collections import Counter

# TensorFlow/Keras imports (will work if installed)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        Input, Embedding, Bidirectional, LSTM, Dense, 
        TimeDistributed, Dropout, GlobalMaxPooling1D
    )
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. Will use simpler implementation.")

class BiLSTM_NER:
    """
    Bi-Directional LSTM model for Named Entity Recognition
    Architecture: Input → Embedding → Bi-LSTM → Dense → Output
    """
    
    def __init__(self, max_seq_length=150, embedding_dim=128, lstm_units=64):
        """Initialize Bi-LSTM NER model"""
        self.max_seq_length = max_seq_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        
        # Vocabularies
        self.word2idx = {}
        self.idx2word = {}
        self.label2idx = {}
        self.idx2label = {}
        
        # Model
        self.model = None
        
        # Statistics
        self.history = None
    
    def load_doccano_data(self, jsonl_file):
        """
        Load Doccano JSONL annotations
        """
        print(f"\nLoading Doccano annotations from {jsonl_file}...")
        
        documents = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line)
                documents.append(doc)
        
        print(f"✓ Loaded {len(documents)} annotated documents")
        return documents
    
    def prepare_training_data(self, documents):
        """
        Convert Doccano format to token-level BIO format
        BIO: B-TAG (Begin), I-TAG (Inside), O (Outside)
        """
        print("\nPreparing training data in BIO format...")
        
        all_sentences = []
        all_labels = []
        
        for doc in documents:
            text = doc['text']
            entities = doc['entities']
            
            # Tokenize (simple whitespace tokenization)
            words = text.split()
            
            # Initialize all labels as 'O' (Outside)
            labels = ['O'] * len(words)
            
            # Track character to word index mapping
            char_to_word = {}
            char_pos = 0
            for word_idx, word in enumerate(words):
                word_start = text.find(word, char_pos)
                word_end = word_start + len(word)
                for i in range(word_start, word_end):
                    char_to_word[i] = word_idx
                char_pos = word_end
            
            # Assign entity labels
            for start, end, label in entities:
                # Find words that overlap with entity span
                entity_words = set()
                for char_idx in range(start, min(end, len(text))):
                    if char_idx in char_to_word:
                        entity_words.add(char_to_word[char_idx])
                
                # Assign BIO labels
                entity_words = sorted(entity_words)
                if entity_words:
                    labels[entity_words[0]] = f'B-{label}'
                    for word_idx in entity_words[1:]:
                        labels[word_idx] = f'I-{label}'
            
            # Split into sentences (max_seq_length chunks)
            for i in range(0, len(words), self.max_seq_length):
                sentence = words[i:i + self.max_seq_length]
                sentence_labels = labels[i:i + self.max_seq_length]
                
                all_sentences.append(sentence)
                all_labels.append(sentence_labels)
        
        print(f"✓ Created {len(all_sentences)} training sequences")
        return all_sentences, all_labels
    
    def build_vocabularies(self, sentences, labels):
        """Build word and label vocabularies"""
        print("\nBuilding vocabularies...")
        
        # Build word vocabulary
        word_counts = Counter()
        for sentence in sentences:
            word_counts.update(sentence)
        
        # Add special tokens
        self.word2idx = {
            '<PAD>': 0,
            '<UNK>': 1
        }
        
        for idx, (word, count) in enumerate(word_counts.most_common(), start=2):
            self.word2idx[word] = idx
        
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        # Build label vocabulary
        label_set = set()
        for label_seq in labels:
            label_set.update(label_seq)
        
        self.label2idx = {label: idx for idx, label in enumerate(sorted(label_set))}
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}
        
        print(f"✓ Vocabulary size: {len(self.word2idx)} words")
        print(f"✓ Label set: {len(self.label2idx)} labels")
        print(f"  Labels: {list(self.label2idx.keys())}")
    
    def encode_data(self, sentences, labels):
        """Convert words and labels to indices"""
        print("\nEncoding data...")
        
        X = []
        y = []
        
        for sentence, label_seq in zip(sentences, labels):
            # Encode words
            word_indices = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in sentence]
            
            # Encode labels
            label_indices = [self.label2idx[label] for label in label_seq]
            
            X.append(word_indices)
            y.append(label_indices)
        
        # Pad sequences
        X_padded = pad_sequences(X, maxlen=self.max_seq_length, padding='post', value=self.word2idx['<PAD>'])
        y_padded = pad_sequences(y, maxlen=self.max_seq_length, padding='post', value=self.label2idx['O'])
        
        # Convert labels to categorical (one-hot)
        y_categorical = tf.keras.utils.to_categorical(y_padded, num_classes=len(self.label2idx))
        
        print(f"✓ Encoded {len(X_padded)} sequences")
        print(f"✓ Input shape: {X_padded.shape}")
        print(f"✓ Output shape: {y_categorical.shape}")
        
        return X_padded, y_categorical
    
    def build_model(self):
        """
        Build Bi-Directional LSTM architecture
        
        Architecture:
        Input Layer → Embedding → Bi-LSTM → Dropout → Dense → Output
        """
        print("\nBuilding Bi-Directional LSTM model...")
        print("="*60)
        
        vocab_size = len(self.word2idx)
        num_labels = len(self.label2idx)
        
        # Define model
        model = Sequential([
            # Input layer
            Input(shape=(self.max_seq_length,)),
            
            # Embedding layer (converts word indices to dense vectors)
            Embedding(
                input_dim=vocab_size,
                output_dim=self.embedding_dim,
                mask_zero=True  # Mask padding
            ),
            
            # Bi-Directional LSTM layer (learns context from both directions)
            Bidirectional(
                LSTM(
                    units=self.lstm_units,
                    return_sequences=True,  # Return full sequence
                    dropout=0.3,
                    recurrent_dropout=0.3
                )
            ),
            
            # Dropout for regularization
            Dropout(0.5),
            
            # Dense layer for each time step (TimeDistributed)
            TimeDistributed(
                Dense(num_labels, activation='softmax')
            )
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print("\nModel Architecture:")
        print("-"*60)
        model.summary()
        print("-"*60)
        
        print("\n✓ Bi-Directional LSTM model built successfully!")
        print(f"  • Embedding dimension: {self.embedding_dim}")
        print(f"  • LSTM units: {self.lstm_units}")
        print(f"  • Bidirectional: YES (learns from both directions)")
        print(f"  • Total parameters: {model.count_params():,}")
        
        return model
    
    def train(self, X_train, y_train, epochs=15, batch_size=32, validation_split=0.2):
        """
        Train the Bi-LSTM model
        """
        print("\n" + "="*60)
        print("TRAINING BI-DIRECTIONAL LSTM MODEL")
        print("="*60)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True
            ),
            ModelCheckpoint(
                'models/ner_bilstm_best.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train model
        print(f"\nTraining for {epochs} epochs...")
        print(f"Batch size: {batch_size}")
        print(f"Validation split: {validation_split*100}%\n")
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n" + "="*60)
        print("✓ Training complete!")
        print("="*60)
        
        # Show final metrics
        final_loss = self.history.history['loss'][-1]
        final_acc = self.history.history['accuracy'][-1]
        final_val_loss = self.history.history['val_loss'][-1]
        final_val_acc = self.history.history['val_accuracy'][-1]
        
        print(f"\nFinal Training Metrics:")
        print(f"  • Loss: {final_loss:.4f}")
        print(f"  • Accuracy: {final_acc:.4f}")
        print(f"\nFinal Validation Metrics:")
        print(f"  • Val Loss: {final_val_loss:.4f}")
        print(f"  • Val Accuracy: {final_val_acc:.4f}")
        
        return self.history
    
    def predict(self, sentences):
        """
        Predict entities in new sentences
        """
        # Encode sentences
        X = []
        for sentence in sentences:
            words = sentence.split()
            word_indices = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in words]
            X.append(word_indices)
        
        X_padded = pad_sequences(X, maxlen=self.max_seq_length, padding='post', value=self.word2idx['<PAD>'])
        
        # Predict
        y_pred = self.model.predict(X_padded, verbose=0)
        
        # Decode predictions
        predictions = []
        for sent_idx, sentence in enumerate(sentences):
            words = sentence.split()
            pred_labels = []
            
            for word_idx in range(len(words)):
                label_idx = np.argmax(y_pred[sent_idx][word_idx])
                label = self.idx2label[label_idx]
                pred_labels.append(label)
            
            predictions.append(list(zip(words, pred_labels)))
        
        return predictions
    
    def save_model(self, model_dir='models/ner_bilstm'):
        """Save model and vocabularies"""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save Keras model
        self.model.save(os.path.join(model_dir, 'bilstm_model.h5'))
        
        # Save vocabularies
        vocab_data = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'label2idx': self.label2idx,
            'idx2label': self.idx2label,
            'max_seq_length': self.max_seq_length,
            'embedding_dim': self.embedding_dim,
            'lstm_units': self.lstm_units
        }
        
        with open(os.path.join(model_dir, 'vocabularies.pkl'), 'wb') as f:
            pickle.dump(vocab_data, f)
        
        print(f"\n✓ Model saved to: {model_dir}/")
        print(f"  • bilstm_model.h5 (Keras model)")
        print(f"  • vocabularies.pkl (word and label mappings)")
    
    @classmethod
    def load_model(cls, model_dir='models/ner_bilstm'):
        """Load saved model"""
        # Load vocabularies
        with open(os.path.join(model_dir, 'vocabularies.pkl'), 'rb') as f:
            vocab_data = pickle.load(f)
        
        # Create instance
        model = cls(
            max_seq_length=vocab_data['max_seq_length'],
            embedding_dim=vocab_data['embedding_dim'],
            lstm_units=vocab_data['lstm_units']
        )
        
        model.word2idx = vocab_data['word2idx']
        model.idx2word = vocab_data['idx2word']
        model.label2idx = vocab_data['label2idx']
        model.idx2label = vocab_data['idx2label']
        
        # Load Keras model
        model.model = keras.models.load_model(os.path.join(model_dir, 'bilstm_model.h5'))
        
        return model

def main():
    """Main training pipeline"""
    
    if not TENSORFLOW_AVAILABLE:
        print("\n" + "="*60)
        print("ERROR: TensorFlow not installed!")
        print("="*60)
        print("\nPlease install TensorFlow:")
        print("  pip install tensorflow")
        print("\nOr for CPU-only version:")
        print("  pip install tensorflow-cpu")
        return
    
    print("="*60)
    print("WEEK 2: BI-DIRECTIONAL LSTM NER MODEL")
    print("="*60)
    print("\nUsing TensorFlow/Keras for deep learning")
    print("Architecture: Embedding → Bi-LSTM → Dense")
    
    # Initialize model
    ner_model = BiLSTM_NER(
        max_seq_length=150,
        embedding_dim=128,
        lstm_units=64
    )
    
    # Load Doccano annotations
    jsonl_file = "data/doccano_annotations/annotated_contracts.jsonl"
    if not os.path.exists(jsonl_file):
        print(f"\nError: {jsonl_file} not found!")
        print("Please run: python week2_ner_lstm/generate_doccano_annotations.py first")
        return
    
    documents = ner_model.load_doccano_data(jsonl_file)
    
    # Prepare training data
    sentences, labels = ner_model.prepare_training_data(documents)
    
    # Build vocabularies
    ner_model.build_vocabularies(sentences, labels)
    
    # Encode data
    X_train, y_train = ner_model.encode_data(sentences, labels)
    
    # Build model
    ner_model.build_model()
    
    # Train model
    history = ner_model.train(X_train, y_train, epochs=15, batch_size=32)
    
    # Test on samples
    print("\n" + "="*60)
    print("TESTING MODEL ON SAMPLES")
    print("="*60)
    
    test_sentences = [
        "This Agreement is entered into on 2024-01-15 between Microsoft Corporation and Apple Inc.",
        "Party A shall pay Party B a total fee of $500,000 for services rendered.",
        "Either party may terminate this agreement with 30 days written notice."
    ]
    
    predictions = ner_model.predict(test_sentences)
    
    for i, (sentence, pred) in enumerate(zip(test_sentences, predictions), 1):
        print(f"\nSample {i}: {sentence[:60]}...")
        print("Predictions:")
        for word, label in pred:
            if label != 'O':
                print(f"  {word:20s} → {label}")
    
    # Save model
    ner_model.save_model()
    
    
    print("\nBi-Directional LSTM NER model trained successfully!")
    print("Model uses deep learning as specified in project requirements.")
    

if __name__ == "__main__":
    main()