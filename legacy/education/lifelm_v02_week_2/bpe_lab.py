from collections import Counter

tokens = list('ma ma')

pairs = list(zip(tokens, tokens[1:]))

print('tokens:', tokens)
print('Adjacent pairs:', pairs)
print('Pair counts:', Counter(pairs))

winner, frequency = Counter(pairs).most_common(1)[0]
print('winning pairs:', winner, 'frequency:', frequency)

merged = []
i = 0

while i < len(tokens):
    if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == winner:
        merged.append(tokens[i] + tokens[i + 1])
        i += 2
    else:
        merged.append(tokens[i])
        i += 1

print("Merged tokens:", merged)

new_pairs = list(zip(merged, merged[1:]))

print("New pair counts:", Counter(new_pairs))
print("Text preserved:", "".join(tokens) == "".join(merged))