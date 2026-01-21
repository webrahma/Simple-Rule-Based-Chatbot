import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout
from tensorflow.keras.optimizers import SGD
import random
import datetime
import os

# تحميل الأدوات اللازمة
lemmatizer = WordNetLemmatizer()
nltk.download('punkt')
nltk.download('punkt_tab') # ضروري في النسخ الحديثة
nltk.download('wordnet')


# --- 1. إعداد البيانات وقاعدة المعرفة (Knowledge Base) ---
words = []
classes = []
documents = []
ignore_words = ['?', '!']

# قراءة ملف intents.json (تأكد من وجود الملف في نفس المجلد)
try:
    data_file = open('intents.json').read()
    intents = json.loads(data_file)
except FileNotFoundError:
    print("خطأ: لم يتم العثور على ملف intents.json. يرجى إنشاؤه أولاً.")
    exit()

for intent in intents['intents']:
    for pattern in intent['patterns']:
        # tokenize words
        w = nltk.word_tokenize(pattern)
        words.extend(w)
        # add to documents
        documents.append((w, intent['tag']))
        # add to classes
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# المعالجة (Lemmatization) وتنظيف البيانات
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# --- 2. تجهيز بيانات التدريب (Training Data) ---
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = doc[0]
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
    for w in words:
        bag.append(1) if w in pattern_words else bag.append(0)
    
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training, dtype=object)

train_x = list(training[:, 0])
train_y = list(training[:, 1])

# --- 3. بناء وتدريب النموذج (Neural Network) ---
model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(train_y[0]), activation='softmax'))

# تحسين SGD (استخدام learning_rate بدلاً من lr للنسخ الحديثة)
sgd = SGD(learning_rate=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

# تدريب وحفظ النموذج
model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=0)
model.save('chatbot_model.h5')
print("Model trained and saved successfully.")

# --- 4. وظائف التشغيل والـ Logging والنظام المختلط (Rule + ML) ---

def log_conversation(user_input, bot_response):
    """حفظ تاريخ المحادثة في ملف نصي"""
    with open("conversation_history.log", "a", encoding="utf-8") as file:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file.write(f"[{timestamp}] User: {user_input}\n")
        file.write(f"[{timestamp}] Bot: {res}\n")
        file.write("-" * 20 + "\n")

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array(bag)

def predict_class(sentence, model):
    # --- شرط تطابق الأنماط (Pattern Matching / Rule Response) ---
    # إذا كانت الجملة تحتوي على كلمات مساعدة محددة، تخطى الشبكة العصبية
    if "help" in sentence.lower() or "ساعدني" in sentence:
        return [{"intent": "help", "probability": "1.0"}]

    p = bow(sentence, words)
    res = model.predict(np.array([p]), verbose=0)[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

def get_response(ints, intents_json):
    if not ints:
        return "عذراً، لم أفهم ذلك. هل يمكنك التوضيح؟"
    tag = ints[0]['intent']
    list_of_intents = intents_json['intents']
    for i in list_of_intents:
        if i['tag'] == tag:
            result = random.choice(i['responses'])
            break
    return result

# --- 5. التفاعل عبر الكونسول (Interactive Console) ---
print("\n" + "="*30)
print("The bot is ready to chat! (Type 'exit' to quit)")
print("="*30)

while True:
    message = input("You: ")
    if message.lower() in ["exit", "quit", "stop"]:
      break
    
    # توقع النية
    ints = predict_class(message, model)
    # الحصول على الرد من القاعدة المعرفية
    res = get_response(ints, intents)
    
    print(f"bot: {res}")
    
    # تسجيل المحادثة
    log_conversation(message, res)