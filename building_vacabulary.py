import re
from text_utilits import convertRawTextIntoTokens, readTexts

def buildVocabulary(texts, topN):
    d = {}
    for reviewRawText in texts:
        tokens = convertRawTextIntoTokens(reviewRawText)
        for tok in tokens:
            d[tok] = d.get(tok, 0) + 1

    items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
    top_words = [word for word, count in items[:topN]]
    return top_words

def saveVocabulary(top_words, outPath):
    with open(outPath, "w",encoding="utf-8") as f:
        for w in top_words:
            f.write(w+"\n")


topN = 40000
texts = readTexts("./train_rec_neg/train_n") + readTexts("./train_rec_pos/train_p")
top_words = buildVocabulary(texts, topN)
saveVocabulary(top_words, "vocab.txt")