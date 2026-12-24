/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  'Diagram and question': 'Schéma et question', 'Local model': 'Modèle local', Reply: 'Réponse', 'What is the current?': 'Quel est le courant ?', 'two decimal places': 'deux décimales',
  'runs on your own card': 'sur votre propre carte', 'through llama.cpp': 'avec llama.cpp', 'The resistors are in series,': 'Les résistances sont en série,', 'so the total is 12 Ω.': 'donc le total est 12 Ω.',
  'I = 12 / 12 = 1 A.': 'I = 12 / 12 = 1 A.', 'only this line is graded': 'seule ligne notée', '1.00 = 1.00, correct': '1.00 = 1.00, correct',
  'one letter': 'une lettre', 'one decimal': 'une décimale', 'whole number': 'nombre entier', 'two decimals': 'deux décimales', 'three decimals': 'trois décimales', 'list of values': 'liste de valeurs',
  Role: 'Rôle', 'same for all questions': 'le même partout', Image: 'Image', 'the diagram, unchanged': 'le schéma, sans modification', Question: 'Question', 'from the dataset': 'des données', 'sets the instruction': 'fixe la consigne', Instruction: 'Consigne', 'added by the project': 'ajoutée par le projet',
  'You are an expert electrical and electronics engineer.': 'You are an expert electrical and electronics engineer.', 'Use only the information visible in the diagram and the question.': 'Use only the information visible in the diagram and the question.',
  'What is the current in A? Hint: Please answer the question requiring': 'What is the current in A? Hint: Please answer the question requiring', 'a floating-point number with': 'a floating-point number with', 'two decimal places.': 'two decimal places.',
  'Give a brief technical explanation. On the last line, write only the': 'Give a brief technical explanation. On the last line, write only the', 'final numeric answer with exactly two decimal places.': 'final numeric answer with exactly two decimal places.',
  'final answer': 'réponse finale', 'exact match': 'texte exact', contains: 'contient', 'token F1': 'F1 des mots',
  'Right, with an explanation': 'Juste, avec explication', 'Right, one number only': 'Juste, un seul nombre', 'Right, written "1 A"': 'Juste, écrit « 1 A »', Wrong: 'Fausse', 'Wrong, but quotes "1.00"': 'Fausse, mais cite « 1.00 »',
  '16 GB card': 'carte de 16 Go', 'size of the files in GiB, 8-bit version with image module': 'taille des fichiers en Gio, version 8 bits avec module image',
};
export const same = /^(?:[a-c]|12 V|BLEU|ROUGE-L|Gemma .*|MiniCPM.*|InternVL.*|Qwen.*|Llama.*|Pixtral.*|1\.00)$/;
export const patterns: [RegExp, string][] = [[/^(\d+)%$/, '$1 %']];
export const altFr: Record<number, string> = {
  1: 'Un schéma électrique et une question sont envoyés à un modèle local. La dernière ligne de sa réponse est lue et comparée à la réponse connue.',
  2: 'Sept questions sur dix sont à choix multiple. La plupart des autres demandent un nombre avec une décimale.',
  3: 'Le message envoyé au modèle : un rôle, l’image, la question d’origine et une consigne sur la dernière ligne.',
  4: 'Six scores pour cinq réponses. Seul le score de réponse finale sépare les trois réponses justes des deux fausses.',
  5: 'Les fichiers des cinq modèles occupent entre 8 et 13 Go, moins que les 16 Go de la carte visée.',
};
