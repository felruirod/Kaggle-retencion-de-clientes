# Proyecto final - Retención de clientes

# Carga de datos
train <- read.csv("train.csv")
test <- read.csv("test.csv")

dim(train)
dim(test)


str(train)
head(train)
summary(train)

# Valores ausentes
colSums(is.na(train))

sum(complete.cases(train))
sum(complete.cases(train) & trimws(train$Surname) != "")

table(train$Exited)
prop.table(table(train$Exited)) * 100

# Análisis exploratorio
library(ggplot2)

ggplot(train, aes(x = factor(Exited), y = Age)) +
  geom_boxplot() +
  labs(x = "Abandono", y = "Edad")

round(prop.table(table(train$Geography, train$Exited), 1) * 100, 2)

round(prop.table(table(train$Gender, train$Exited), 1) * 100, 2)

round(prop.table(table(train$NumOfProducts, train$Exited), 1) * 100, 2)

table(train$NumOfProducts, train$Exited)

round(prop.table(table(train$IsActiveMember, train$Exited), 1) * 100, 2)


# Preprocesamiento
id_test <- test$CustomerId

train$CustomerId <- NULL
train$Surname <- NULL

test$CustomerId <- NULL
test$Surname <- NULL

dim(train)
dim(test)

colSums(is.na(train))
colSums(is.na(test))

# Entrenamiento y validación
library(caret)

set.seed(123)

indice <- createDataPartition(factor(train$Exited),
                              p = 0.8, list = FALSE)

entrenamiento <- train[indice, ]
validacion <- train[-indice, ]

dim(entrenamiento)
dim(validacion)

# Valores de sustitución
mediana_credito <- median(entrenamiento$CreditScore, na.rm = TRUE)
mediana_saldo <- median(entrenamiento$Balance, na.rm = TRUE)
mediana_salario <- median(entrenamiento$EstimatedSalary, na.rm = TRUE)

moda_productos <- as.numeric(names(which.max(table(entrenamiento$NumOfProducts))))
moda_tarjeta <- as.numeric(names(which.max(table(entrenamiento$HasCrCard))))

mediana_credito
mediana_saldo
mediana_salario
moda_productos
moda_tarjeta


# Sustitución de valores ausentes
completar <- function(datos) {
  datos$CreditScore[is.na(datos$CreditScore)] <- mediana_credito
  datos$Balance[is.na(datos$Balance)] <- mediana_saldo
  datos$EstimatedSalary[is.na(datos$EstimatedSalary)] <- mediana_salario
  datos$NumOfProducts[is.na(datos$NumOfProducts)] <- moda_productos
  datos$HasCrCard[is.na(datos$HasCrCard)] <- moda_tarjeta
  return(datos)
}

entrenamiento <- completar(entrenamiento)
validacion <- completar(validacion)
test <- completar(test)

sum(is.na(entrenamiento))
sum(is.na(validacion))
sum(is.na(test))


# Variables categóricas
entrenamiento$Geography <- factor(entrenamiento$Geography)
entrenamiento$Gender <- factor(entrenamiento$Gender)

validacion$Geography <- factor(validacion$Geography)
validacion$Gender <- factor(validacion$Gender)

test$Geography <- factor(test$Geography)
test$Gender <- factor(test$Gender)

entrenamiento$Exited <- factor(entrenamiento$Exited)
validacion$Exited <- factor(validacion$Exited)

str(entrenamiento)

# Regresión logística
modelo_log <- glm(Exited ~ ., data = entrenamiento,
                  family = binomial)

summary(modelo_log)

prob_log <- predict(modelo_log, validacion, type = "response")

pred_log <- factor(ifelse(prob_log >= 0.5, 1, 0),
                   levels = c(0, 1))

cm_log <- confusionMatrix(pred_log, validacion$Exited,
                          positive = "1")

cm_log

cm_log$byClass["F1"]

# Árbol de decisión
library(rpart)

set.seed(123)

modelo_arbol <- rpart(Exited ~ ., data = entrenamiento,
                      method = "class")

print(modelo_arbol)

pred_arbol <- predict(modelo_arbol, validacion, type = "class")

cm_arbol <- confusionMatrix(pred_arbol, validacion$Exited,
                            positive = "1")

cm_arbol
cm_arbol$byClass["F1"]

install.packages("randomForest")

# Random Forest
library(randomForest)

set.seed(123)

modelo_rf <- randomForest(Exited ~ ., data = entrenamiento,
                          ntree = 500, importance = TRUE)

modelo_rf


pred_rf <- predict(modelo_rf, validacion)

cm_rf <- confusionMatrix(pred_rf, validacion$Exited,
                         positive = "1")

cm_rf
cm_rf$byClass["F1"]

# Ajuste del umbral
prob_oob <- modelo_rf$votes[, "1"]

umbrales <- seq(0.20, 0.60, 0.05)

resultados <- sapply(umbrales, function(u) {
  pred <- factor(ifelse(prob_oob >= u, 1, 0),
                 levels = c(0, 1))
  
  cm <- confusionMatrix(pred, entrenamiento$Exited,
                        positive = "1")
  
  unname(cm$byClass["F1"])
})

data.frame(Umbral = umbrales, F1 = resultados)


prob_rf <- predict(modelo_rf, validacion, type = "prob")[, "1"]

pred_rf30 <- factor(ifelse(prob_rf >= 0.30, 1, 0),
                    levels = c(0, 1))

cm_rf30 <- confusionMatrix(pred_rf30, validacion$Exited,
                           positive = "1")

cm_rf30
cm_rf30$byClass["F1"]

# Predicción final
prob_test <- predict(modelo_rf, test, type = "prob")[, "1"]

pred_test <- ifelse(prob_test >= 0.30, 1, 0)

resultado <- data.frame(
  CustomerId = id_test,
  Exited = pred_test
)

head(resultado)
dim(resultado)
table(resultado$Exited)

write.csv(resultado, "predicciones.csv", row.names = FALSE)