from sklearn.ensemble import RandomForestClassifier

# Dados de exemplo
# [nota, frequencia]
X = [
    [9, 95],
    [8, 90],
    [7, 85],
    [6, 80],
    [5, 70],
    [4, 60],
    [3, 50]
]

# 1 = aprovado
# 0 = reprovado
y = [1, 1, 1, 1, 0, 0, 0]

modelo = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

modelo.fit(X, y)

novo_aluno = [[6.5, 82]]

resultado = modelo.predict(novo_aluno)

if resultado[0] == 1:
    print("Aluno APROVADO")
else:
    print("Aluno REPROVADO")