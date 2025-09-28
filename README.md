# Character Prediction using RNN

This Python script demonstrates a simple **Recurrent Neural Network (RNN)** for character-level prediction using TensorFlow/Keras. The model learns a repeating pattern in a small text sequence and predicts the next character based on previous characters.

---

## Features

* Prepares a toy text dataset.
* Converts text into integer sequences.
* Creates input-output pairs for RNN training.
* Builds a **SimpleRNN** model.
* Trains the model on the data.
* Predicts the next character for a given input sequence.

---

## Requirements

* Python 3.x
* NumPy
* TensorFlow (2.x)
* Keras (included in TensorFlow 2.x)

Install dependencies using pip:

```bash
pip install numpy tensorflow
```

---

## Code Overview

### 1. Prepare Dataset

```python
text = "hellohellohellohello"
chars = sorted(list(set(text)))
char_to_int = {c:i for i, c in enumerate(chars)}
int_to_char = {i:c for i, c in enumerate(chars)}
```

### 2. Convert Text to Integer Sequence

```python
encoded = [char_to_int[c] for c in text]
```

### 3. Create Input-Output Pairs

```python
seq_length = 3
X, Y = [], []
for i in range(len(encoded) - seq_length):
    X.append(encoded[i:i+seq_length])
    Y.append(encoded[i+seq_length])
```

### 4. One-hot Encode Output

```python
from tensorflow.keras.utils import to_categorical
Y = to_categorical(Y, num_classes=len(chars))
X = np.array(X).reshape((len(X), seq_length, 1))
```

### 5. Build RNN Model

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

model = Sequential()
model.add(SimpleRNN(16, activation='tanh', input_shape=(seq_length,1)))
model.add(Dense(len(chars), activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
```

### 6. Train Model

```python
model.fit(X, Y, epochs=300, verbose=0)
```

### 7. Test Prediction

```python
test_input = ["h","e","l"]
encoded_input = np.array([[char_to_int[c] for c in test_input]]).reshape((1, seq_length, 1))
pred = model.predict(encoded_input, verbose=0)
predict_char = int_to_char[np.argmax(pred)]
print("Input:", test_input, "-> Predict next char:", predict_char)
```

---

## How to Run

Save the script as `char_prediction_rnn.py` and run:

```bash
python char_prediction_rnn.py
```

The output will show the predicted next character based on the input sequence.

---

## Example Output

```
unique charcters: ['e', 'h', 'l', 'o']
Char to integer: {'e': 0, 'h': 1, 'l': 2, 'o': 3}
integer to char: {0: 'e', 1: 'h', 2: 'l', 3: 'o'}
Converted text to interger sequence: [1, 0, 2, 2, 3, 1, 0, 2, 2, 3, ...]
Input: ['h', 'e', 'l'] -> Predict next char: l
```

---

## Notes

* This is a toy example with a very small dataset.
* Increasing dataset size and RNN units can improve accuracy.
* You can modify `seq_length` to experiment with different input sequence lengths.
