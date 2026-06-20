from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import matplotlib.pyplot as plt

# Dados de exemplo
# [nota, frequência]
X = [
    [9, 95],
    [8, 90],
    [7, 85],
    [6, 80],
    [5, 70],
    [4, 60],
    [3, 50]
]

# 1 = Aprovado | 0 = Reprovado
y = [1, 1, 1, 1, 0, 0, 0]

# Criando a Árvore de Decisão
modelo = DecisionTreeClassifier()

# Treinando o modelo
modelo.fit(X, y)

# Testando um novo aluno
novo_aluno = [[5.5, 70]]

resultado = modelo.predict(novo_aluno)

if resultado[0] == 1:
    print("Aluno APROVADO")
else:
    print("Aluno REPROVADO")

# Exibindo a árvore
plt.figure(figsize=(8, 5))
tree.plot_tree(
    modelo,
    feature_names=["Nota", "Frequência"],
    class_names=["Reprovado", "Aprovado"],
    filled=True
)

plt.show()