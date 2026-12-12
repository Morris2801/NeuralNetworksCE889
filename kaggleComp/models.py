import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

#Constantes 
WINDOW = 28
HORIZON = 48
MIN_OBSERVED = 0.5 #Subjetivo la vdd, tomé 50% pero podría ser exigente con 70% de window con data, o laxo con 0.25
CAT_COLS = ["Store", "DayOfWeek", "Month", "Year", "StoreType",
            "Assortment", "StateHoliday", "PromoInterval"]
CONT_COLS = ["Promo", "SchoolHoliday", "CompetitionDistance",
             "CompetitionOpenMonths", "Promo2Active", "IsMonthStart", "IsMonthEnd"]

inp = keras.Input(shape=(3,))
x = layers.Dense(4, activation="relu")(inp)
out = layers.Dense(1)(x)
model = keras.Model(inputs=inp, outputs=out)
model.summary()
#Eso eran pruebas, ignorar ^^ 

def tabular_branch(cat_sizes, n_cont): #n_cont debiera ser 8
    cat_inputs = []
    embedded = []
    for col in CAT_COLS:
        cat_input = keras.Input(shape=(1,), dtype="int32", name=col)
        dim = min(50, (cat_sizes[col] + 1)//2)
        emb = layers.Embedding(input_dim=cat_sizes[col], output_dim=dim)(cat_input)
        #print(store_emb.shape)
        vec = layers.Flatten()(emb)
        #print(store_vec.shape)
        cat_inputs.append(cat_input)
        embedded.append(vec)
    cont_input = keras.Input(shape=(n_cont,), name="cont")
    tab_vector = layers.Concatenate()(embedded + [cont_input])
    print(tab_vector.shape)
    return cat_inputs, cont_input, tab_vector

def fusion_head(temporal_vector, tab_vector, output_bias): 
    full_vec = layers.Concatenate()([temporal_vector, tab_vector])
    layer3 = layers.Dense(256, activation="relu")(full_vec)
    layer4_randomswitch = layers.Dropout(0.25)(layer3)
    layer5 = layers.Dense(64, activation="relu")(layer4_randomswitch)
    output_layer = layers.Dense(1, bias_initializer=keras.initializers.Constant(output_bias))(layer5) # SIN ACTIVATION FUNCTION PORQUE ESTO YA ES EL NUMERO REAL como en LanderGame
    return output_layer

def build_cnn(cat_sizes, n_cont, output_bias):  #predicted .shape: (14d x 32channels) + 78 = 448 + 78 = 526
    seq_input = keras.Input(shape=(28,6),name="seq")   #28 days, 6 fetures per day
    #print(seq_input.shape)
    layer1 = layers.Conv1D(32, kernel_size=7, padding="same", activation="relu")(seq_input) # Agregar canales para que sean 32
    #print(layer1.shape)
    layer2 = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(layer1)
    #print(layer2.shape)
    pooling = layers.MaxPooling1D(pool_size=2)(layer2)
    #print(pooling.shape)
    cnn_vector = layers.Flatten()(pooling)

    cat_inputs, cont_input, tab_vector = tabular_branch(cat_sizes, n_cont)
    output = fusion_head(cnn_vector, tab_vector, output_bias)

    return keras.Model(inputs=[seq_input, cont_input] + cat_inputs, outputs=output, name="cnn")

def build_lstm(cat_sizes, n_cont, output_bias): #predicted .shape: ()
    seq_input = keras.Input(shape=(28,6),name="seq")#28 days, 6 fetures per day
    #print(seq_input.shape)
    layer1 = layers.LSTM(64, return_sequences=True)(seq_input) #64 features per timestep/day y regreso también la secuencia de nuevo (None, 28,64)
    temporal_vec = layers.LSTM(64)(layer1) #ya no regreso secuencia de días, shape 64
    cat_inputs, cont_input, tab_vector = tabular_branch(cat_sizes, n_cont)
    output = fusion_head(temporal_vec, tab_vector, output_bias) #shape 64+78tabs = 142

    return keras.Model(inputs=[seq_input, cont_input] + cat_inputs, outputs=output, name="cnn")


def build_cnn_lstm(cat_sizes, n_cont, output_bias): 
    seq_input = keras.Input(shape=(28,6), name="seq") #None,28,6
    layer1 = layers.Conv1D(32, kernel_size=7, padding="same", activation="relu")(seq_input) #None, 28,32
    layer2 = layers.Conv1D(32, kernel_size = 3, padding ="same", activation="relu")(layer1) #None, 28,32
    layer3 = layers.LSTM(64, return_sequences=True)(layer2) #none, 28,64
    temporal_vec = layers.LSTM(64)(layer3) #None, 64 because return_sequences=False -> ya no regreso 28dias
    cat_inputs, cont_input, tab_vector = tabular_branch(cat_sizes, n_cont) #64+78=142
    output = fusion_head(temporal_vec, tab_vector, output_bias) #shapefinal None,1
    return keras.Model(inputs = [seq_input, cont_input] + cat_inputs, outputs=output, name="cnn_lstm")







def make_inputs(x_seq, x_cat, x_cont): 
    inputs = {"seq": x_seq, "cont": x_cont}
    for j, col in enumerate(CAT_COLS):
        inputs[col] = x_cat[:,j]
    return inputs


def rmspe(y_true, y_pred): 
    n = len(y_true)
    sumres = 0
    for i in range(n): 
        sumres += ((y_true[i] - y_pred[i]) / y_true[i])**2
    return np.sqrt( (1/n) * sumres ) #Probably there's a more efficient/"Pythonic" way to do it 
