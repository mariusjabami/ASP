#ifndef ASP_DATA_H
#define ASP_DATA_H

typedef struct {
    float** X;
    float** y;
    int samples;
    int features;
    int outputs;
} Dataset;

// n_outputs: número de colunas de target no CSV (vem da arch)
// O loader lê: primeiras (total_cols - n_outputs) = features
//              últimas n_outputs = targets
Dataset carregar_csv(const char* caminho, int tem_cabecalho, int n_outputs);
void liberar_dataset(Dataset* dados);

#endif
