#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "data.h"

Dataset carregar_csv(const char* caminho, int tem_cabecalho, int n_outputs) {
    FILE* f = fopen(caminho, "r");
    Dataset dados = {0};

    if (!f) {
        printf("ERRO: Não abriu %s\n", caminho);
        return dados;
    }

    if (n_outputs < 1) n_outputs = 1;   // segurança

    char linha[1024];
    int capacidade = 100;
    dados.X = malloc(capacidade * sizeof(float*));
    dados.y = malloc(capacidade * sizeof(float*));

    int primeira_linha = 1;
    int total_cols = 0;

    while (fgets(linha, sizeof(linha), f)) {
        // Pula cabeçalho
        if (tem_cabecalho && primeira_linha) {
            primeira_linha = 0;
            continue;
        }

        // Remove newline
        linha[strcspn(linha, "\r\n")] = 0;

        // Pula linha vazia (só espaços/tabs)
        int vazia = 1;
        for (char* p = linha; *p; p++) {
            if (*p != ' ' && *p != '\t') { vazia = 0; break; }
        }
        if (vazia) continue;

        // Primeira linha útil: conta colunas e calcula features
        if (total_cols == 0) {
            total_cols = 1;
            for (char* p = linha; *p; p++)
                if (*p == ',') total_cols++;

            dados.outputs  = n_outputs;
            dados.features = total_cols - n_outputs;

            if (dados.features < 1) {
                printf("ERRO: CSV tem %d coluna(s), mas n_outputs=%d\n",
                       total_cols, n_outputs);
                printf("      → não sobra nenhuma feature\n");
                fclose(f);
                free(dados.X);
                free(dados.y);
                return (Dataset){0};
            }
        }

        if (dados.samples >= capacidade) {
            capacidade *= 2;
            dados.X = realloc(dados.X, capacidade * sizeof(float*));
            dados.y = realloc(dados.y, capacidade * sizeof(float*));
        }

        dados.X[dados.samples] = malloc(dados.features * sizeof(float));
        dados.y[dados.samples] = malloc(dados.outputs * sizeof(float));

        char* token = strtok(linha, ",");
        for (int i = 0; i < dados.features && token; i++) {
            dados.X[dados.samples][i] = atof(token);
            token = strtok(NULL, ",");
        }
        for (int i = 0; i < dados.outputs && token; i++) {
            dados.y[dados.samples][i] = atof(token);
            token = strtok(NULL, ",");
        }

        dados.samples++;
    }

    fclose(f);

    if (dados.samples > 0) {
        printf("CSV: %d amostras, %d features, %d saída(s)\n",
               dados.samples, dados.features, dados.outputs);
    } else {
        printf("AVISO: CSV vazio\n");
        free(dados.X);
        free(dados.y);
        dados.X = NULL;
        dados.y = NULL;
    }

    return dados;
}

void liberar_dataset(Dataset* dados) {
    if (!dados || !dados->X) return;

    for (int i = 0; i < dados->samples; i++) {
        free(dados->X[i]);
        free(dados->y[i]);
    }

    free(dados->X);
    free(dados->y);

    dados->X = NULL;
    dados->y = NULL;
    dados->samples = 0;
    dados->features = 0;
    dados->outputs = 0;
}
