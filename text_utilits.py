import re
def normalize(reviewRawText):
    reviewRawText = reviewRawText.lower()

    reviewRawText = re.sub(r'([!?]+)', r' \1 ', reviewRawText)
    reviewRawText = re.sub(r"[,.():;\"]", " ", reviewRawText)
    reviewRawText = re.sub(r"\b(?:a|an|the)\b", " ", reviewRawText)

    return reviewRawText

def convertRawTextIntoTokens(reviewRawText):
    reviewRawText = normalize(reviewRawText)
    singleWords = reviewRawText.split()
    doubleWords = []
    for i in range(1, len(singleWords)):
        doubleWords.append(singleWords[i-1] + "##" +  singleWords[i])

    return singleWords + doubleWords

def readTexts(directoryPath):
    texts = []
    for i in range(0, 700):
        currentFilePath = directoryPath + str(i).zfill(3)
        with open(currentFilePath, "r") as f:
            texts.append(f.read())
    
    return texts
