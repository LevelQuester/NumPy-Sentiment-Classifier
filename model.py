from text_utilits import convertRawTextIntoTokens, readTexts
import numpy as np

def getPrediction(reviews, word2id, phi, theta, theta_0, phi_0):
    inputX = np.zeros((len(reviews), len(word2id)), dtype=np.float32)
    for i, review in enumerate(reviews):
        inputX[i] = mapTextToInput(review, word2id)

    Y = shalow_N_1_4(inputX, phi, theta, theta_0, phi_0)
    
    return np.where(Y >= 0.0, 1, -1)

def get_vocabulary(outPath):
    with open(outPath,"r",encoding="utf-8") as f:
        word2id = {w.strip(): i for i, w in enumerate(f)}
    return word2id

def mapTextToInput(review, word2id):
    x = np.zeros(len(word2id), dtype=np.float32)
    tokens = convertRawTextIntoTokens(review)
    for tok in tokens:
        j = word2id.get(tok)
        if j is not None: x[j] += 1

    return x

def createTrainData(directoryPath, correctAnswer, word2id):
    texts = readTexts(directoryPath)
    X_train = np.zeros((len(texts), len(word2id)), dtype=np.float32)
    Y_train = np.full(len(texts), correctAnswer, dtype=np.float32)
    for i, text in enumerate(texts):
        X_train[i] = mapTextToInput(text, word2id)

    return X_train, Y_train

def activation(pre):
    return np.maximum(0, pre)

def shalow_N_1_4(X_train, phi, theta, theta_0, phi_0):
    pre = X_train @ theta.T + theta_0        # (B, 4) + (4,) -> (B, 4)
    act = activation(pre)                           # (B, 4)
    y = act @ phi + phi_0

    return y

def computeLoss(X_train, Y_train, phi, theta, theta_0, phi_0):
    Y_predict = shalow_N_1_4(X_train, phi, theta, theta_0, phi_0)
    m = -Y_train*Y_predict
    loss = np.mean(np.logaddexp(0.0, m))
    return loss


def compute_gradient(X_train, Y_train, phi, theta, theta_0, phi_0):
    n = X_train.shape[0]
    pre = X_train @ theta.T + theta_0
    act = np.maximum(pre, 0.0)
    Z = act @ phi + phi_0
    t = Y_train * Z
    sigma = 1.0 / (1.0 + np.exp(t))
    g = -(Y_train * sigma) / n

    D_phi = act.T @ g
    D_phi_0 = g.mean()

    M = (pre > 0).astype(X_train.dtype)
    Ghid = (g[:, None] * phi[None, :]) * M

    D_theta = Ghid.T @ X_train
    D_theta_0 = Ghid.mean(axis=0)

    return D_phi, D_theta, D_theta_0, D_phi_0


def gradient_descent_step(X_train, Y_train, phi, theta, theta_0, phi_0, alpha):
    D_phi, D_theta, D_theta_0, D_phi_0 = compute_gradient(X_train, Y_train, phi, theta, theta_0, phi_0)

    phi = phi - alpha*D_phi
    theta = theta - alpha*D_theta
    theta_0 = theta_0 - alpha*D_theta_0
    phi_0 = phi_0 - alpha*D_phi_0

    return phi, theta, theta_0, phi_0


word2id = get_vocabulary("vocab.txt")

X_neg, y_neg = createTrainData("./train_rec_neg/train_n", -1, word2id)
X_pos, y_pos = createTrainData("./train_rec_pos/train_p",  1, word2id)

X_train = np.vstack([X_neg, X_pos])
Y_train = np.concatenate([y_neg, y_pos])

rng = np.random.default_rng(42)
V = len(word2id)

theta  = (rng.standard_normal((4, V), dtype=np.float32) * np.sqrt(2.0 / V)).astype(np.float32)  # He для ReLU
theta_0 = np.zeros(4, dtype=np.float32)

phi   = (rng.standard_normal(4, dtype=np.float32) * 0.01).astype(np.float32)
phi_0 = np.float32(0.0)


alpha = 0.01
epochs = 1000

for ep in range(epochs):
    loss = computeLoss(X_train, Y_train, phi, theta, theta_0, phi_0)
    phi, theta, theta_0, phi_0 = gradient_descent_step(
        X_train, Y_train, phi, theta, theta_0, phi_0, alpha
    )
    print(f"epoch {ep+1}/{epochs} loss={loss:.4f}")

Z = shalow_N_1_4(X_train, phi, theta, theta_0, phi_0)
Y_hat = np.where(Z >= 0.0, 1, -1)
acc = (Y_hat == Y_train).mean() * 100
print(f"Train accuracy: {acc:.2f}%")

reviews = []
for i in range(0, 600):
    path = "./test_rec/test_rec/rec_" + str(i)
    with open(path, "r") as f:
        reviews.append(f.read())

prediction = getPrediction(reviews, word2id, phi, theta, theta_0, phi_0)

with open("./test_rec/oceny_test_rec_prediction.out","w",encoding="utf-8") as f:
    for i in range(0, 600):
        f.write(f"rec_{i} {int(prediction[i])}\n")







