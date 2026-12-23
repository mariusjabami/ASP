#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include "src/core/asp.h"

// ==================== DECLARAÇÕES ====================
void mostrar_ajuda();
float* parse_entrada(const char* str, int* tamanho);
void mostrar_config(const char* caminho_modelo);
int parece_numerica(const char* linha);

// ==================== MAIN ====================
int main(int argc, char** argv) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════╗\n");
    printf("║            ASP - INFERÊNCIA                      ║\n");
    printf("║            Sistema de Previsão                   ║\n");
    printf("╚══════════════════════════════════════════════════╝\n\n");

    char caminho_modelo[256] = "";
    char entrada_str[1024] = "";
    char arquivo_entrada[256] = "";
    int modo_batch = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i+1 < argc) {
            strncpy(caminho_modelo, argv[++i], 255);
        }
        else if (strcmp(argv[i], "--input") == 0 && i+1 < argc) {
            strncpy(entrada_str, argv[++i], 1023);
        }
        else if (strcmp(argv[i], "--file") == 0 && i+1 < argc) {
            strncpy(arquivo_entrada, argv[++i], 255);
            modo_batch = 1;
        }
        else if (strcmp(argv[i], "--help") == 0) {
            mostrar_ajuda();
            return 0;
        }
        else if (strcmp(argv[i], "--info") == 0 && i+1 < argc) {
            mostrar_config(argv[++i]);
            return 0;
        }
    }

    if (caminho_modelo[0] == '\0') {
        printf("❌ ERRO: Especifique um modelo com --model\n");
        mostrar_ajuda();
        return 1;
    }
    if (!modo_batch && entrada_str[0] == '\0') {
        printf("❌ ERRO: Especifique entrada com --input ou --file\n");
        mostrar_ajuda();
        return 1;
    }

    // ==================== CARREGA MODELO ====================
    printf("📂 Carregando modelo: %s\n", caminho_modelo);
    ASP_Rede* rede = asp_carregar(caminho_modelo);
    if (!rede) {
        printf("❌ ERRO: Não foi possível carregar o modelo\n");
        printf("   Verifique se a pasta contém pesos.asp e config.asp\n");
        return 1;
    }
    printf("   ✅ Modelo carregado com sucesso!\n");
    asp_info(rede);

    // ==================== MODO SINGLE ====================
    if (!modo_batch) {
        printf("\n🔮 Previsão Single:\n");
        printf("   Entrada: %s\n", entrada_str);

        int tamanho_entrada;
        float* entrada = parse_entrada(entrada_str, &tamanho_entrada);
        if (!entrada) {
            printf("❌ ERRO: Entrada inválida\n");
            asp_liberar(rede);
            return 1;
        }
        if (tamanho_entrada != rede->neuronios[0]) {
            printf("❌ ERRO: Entrada tem %d valores, mas modelo espera %d\n",
                   tamanho_entrada, rede->neuronios[0]);
            free(entrada);
            asp_liberar(rede);
            return 1;
        }

        float* resultado = asp_prever(rede, entrada);
        printf("\n✅ RESULTADO:\n   ");
        for (int i = 0; i < rede->camadas; i++) {
            printf("%d", rede->neuronios[i]);
            if (i < rede->camadas-1) printf("→");
        }
        printf(" = ");

        if (rede->neuronios[rede->camadas-1] == 1) {
            printf("%.6f", resultado[0]);
            if (strcmp(rede->ativacao, "sigmoid") == 0) {
                printf(" (%.1f%% chance)", resultado[0] * 100);
            } else if (strcmp(rede->ativacao, "degrau") == 0) {
                printf(" → %s", resultado[0] > 0.5 ? "CLASSE 1" : "CLASSE 0");
            }
        } else {
            printf("[");
            for (int i = 0; i < rede->neuronios[rede->camadas-1]; i++) {
                printf("%.4f", resultado[i]);
                if (i < rede->neuronios[rede->camadas-1]-1) printf(", ");
            }
            printf("]");
        }
        printf("\n");
        free(entrada);
        free(resultado);
    }

    // ==================== MODO BATCH ====================
    else {
        printf("\n📊 Modo Batch: %s\n", arquivo_entrada);

        FILE* f = fopen(arquivo_entrada, "r");
        if (!f) {
            printf("❌ ERRO: Não foi possível abrir %s\n", arquivo_entrada);
            asp_liberar(rede);
            return 1;
        }

        char linha[1024];
        int linha_num = 0;
        int amostra_num = 0;

        // regressão
        float soma_abs = 0.0f, soma_sq = 0.0f, soma_ape = 0.0f;
        int n_metric = 0;

        // classificação
        int acertos = 0, total = 0;
        int tp = 0, tn = 0, fp = 0, fn = 0;

        const float TOL = 0.05f;

        printf("\n📈 RESULTADOS:\n");
        printf("   AMOSTRA | ENTRADA → SAÍDA\n");
        printf("   --------\n");

        while (fgets(linha, sizeof(linha), f)) {
            linha_num++;
            linha[strcspn(linha, "\r\n")] = 0;
            if (strlen(linha) == 0) continue;

            if (!parece_numerica(linha)) {
                printf("   [header ignorado: linha %d]\n", linha_num);
                continue;
            }

            // target = última coluna
            char* ultima_virgula = strrchr(linha, ',');
            int tem_target = (ultima_virgula != NULL);
            char entrada_para_parse[1024];
            float target_real = 0.0f;

            if (tem_target) {
                *ultima_virgula = '\0';
                strcpy(entrada_para_parse, linha);
                target_real = atof(ultima_virgula + 1);
            } else {
                strcpy(entrada_para_parse, linha);
            }

            int tamanho_entrada;
            float* entrada = parse_entrada(entrada_para_parse, &tamanho_entrada);

            if (!entrada || tamanho_entrada != rede->neuronios[0]) {
                printf("   %7s | ERRO: entrada inválida (esperado %d, veio %d)\n",
                       "-", rede->neuronios[0], tamanho_entrada);
                if (entrada) free(entrada);
                continue;
            }

            amostra_num++;
            float* resultado = asp_prever(rede, entrada);

            printf("   %7d | ", amostra_num);
            if (tamanho_entrada <= 5) {
                for (int i = 0; i < tamanho_entrada; i++) {
                    printf("%.2f", entrada[i]);
                    if (i < tamanho_entrada-1) printf(",");
                }
            } else {
                printf("[%d valores]", tamanho_entrada);
            }
            printf(" → ");

            if (rede->neuronios[rede->camadas-1] == 1) {
                printf("%.4f", resultado[0]);

                if (tem_target) {
                    float erro = resultado[0] - target_real;
                    float abs_erro = fabsf(erro);

                    soma_abs += abs_erro;
                    soma_sq  += erro * erro;
                    if (fabsf(target_real) > 1e-6f)
                        soma_ape += abs_erro / fabsf(target_real);
                    n_metric++;

                    int pred_c = (resultado[0] > 0.5f) ? 1 : 0;
                    int real_c = (target_real  > 0.5f) ? 1 : 0;

                    if (pred_c == real_c) { printf(" ✅"); acertos++; }
                    else                  { printf(" ❌ (real: %.4f)", target_real); }
                    total++;

                    if      (pred_c == 1 && real_c == 1) tp++;
                    else if (pred_c == 0 && real_c == 0) tn++;
                    else if (pred_c == 1 && real_c == 0) fp++;
                    else                                 fn++;
                }
            } else {
                printf("[");
                for (int i = 0; i < rede->neuronios[rede->camadas-1]; i++) {
                    printf("%.4f", resultado[i]);
                    if (i < rede->neuronios[rede->camadas-1]-1) printf(",");
                }
                printf("]");
            }
            printf("\n");
            free(entrada);
            free(resultado);
        }
        fclose(f);

        // ==================== MÉTRICAS ====================
        if (n_metric > 0) {
            // REGRESSÃO
            float mae  = soma_abs / n_metric;
            float rmse = sqrtf(soma_sq / n_metric);
            float mape = (soma_ape / n_metric) * 100.0f;

            printf("\n══════════════════════════════════════════════════\n");
            printf("📊 MÉTRICAS DE REGRESSÃO\n");
            printf("══════════════════════════════════════════════════\n");
            printf("   MAE  (Mean Absolute Error)       : %.6f\n", mae);
            printf("   RMSE (Root Mean Squared Error)   : %.6f\n", rmse);
            printf("   Razão RMSE/MAE                   : %.2f\n",
                   mae > 0 ? rmse / mae : 0.0f);
            printf("   MAPE (Mean Abs Percentage Error) : %.2f%%\n", mape);

            // CLASSIFICAÇÃO
            float acc  = (float)acertos / total * 100.0f;
            float prec = (tp + fp) > 0 ? (float)tp / (tp + fp) * 100.0f : 0.0f;
            float rec  = (tp + fn) > 0 ? (float)tp / (tp + fn) * 100.0f : 0.0f;
            float f1   = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0.0f;

            printf("\n══════════════════════════════════════════════════\n");
            printf("📊 MÉTRICAS DE CLASSIFICAÇÃO (threshold > 0.5)\n");
            printf("══════════════════════════════════════════════════\n");
            printf("   Acurácia  : %d/%d = %.2f%%\n", acertos, total, acc);
            printf("   Precision : %.2f%%\n", prec);
            printf("   Recall    : %.2f%%\n", rec);
            printf("   F1-score  : %.2f%%\n", f1);
            printf("\n   Confusion Matrix:\n");
            printf("                    Predito 0   Predito 1\n");
            printf("   Real 0           %9d   %9d\n", tn, fp);
            printf("   Real 1           %9d   %9d\n", fn, tp);

            printf("\n══════════════════════════════════════════════════\n");
        } else {
            printf("\n📊 (sem target real no arquivo — modo predição pura)\n");
        }
    }

    asp_liberar(rede);
    printf("\n✅ INFERÊNCIA CONCLUÍDA!\n\n");
    return 0;
}

// ==================== AUXILIARES ====================
int parece_numerica(const char* linha) {
    const char* p = linha;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '\0') return 0;
    return (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.');
}

float* parse_entrada(const char* str, int* tamanho) {
    *tamanho = 1;
    for (int i = 0; str[i]; i++) if (str[i] == ',') (*tamanho)++;

    float* array = malloc(*tamanho * sizeof(float));
    if (!array) return NULL;

    char* copia = malloc(strlen(str) + 1);
    if (!copia) { free(array); return NULL; }
    strcpy(copia, str);

    char* token = strtok(copia, ",");
    int idx = 0;
    while (token && idx < *tamanho) {
        while (isspace((unsigned char)*token)) token++;
        array[idx++] = atof(token);
        token = strtok(NULL, ",");
    }
    free(copia);
    return array;
}

void mostrar_config(const char* caminho_modelo) {
    char config_path[512];
    snprintf(config_path, sizeof(config_path), "%s/config.asp", caminho_modelo);
    FILE* f = fopen(config_path, "r");
    if (!f) { printf("❌ Não encontrou config.asp em %s\n", caminho_modelo); return; }
    printf("\n📄 CONFIGURAÇÃO DO MODELO: %s\n", caminho_modelo);
    printf("══════════════════════════════════════════════════\n");
    char linha[256];
    while (fgets(linha, sizeof(linha), f)) printf("%s", linha);
    fclose(f);
    printf("══════════════════════════════════════════════════\n");
}

void mostrar_ajuda() {
    printf("USO: asp_predict --model PASTA_MODELO [OPÇÕES]\n");
    printf("\nOPÇÕES:\n");
    printf("  --model PASTA    Pasta do modelo treinado (OBRIGATÓRIO)\n");
    printf("  --input VALORES  Entrada para previsão (ex: \"1,2,3,4\")\n");
    printf("  --file ARQUIVO   Arquivo com múltiplas entradas (uma por linha)\n");
    printf("  --info PASTA     Mostra configuração do modelo sem prever\n");
    printf("  --help           Mostra esta ajuda\n");
    printf("\nMÉTRICAS:\n");
    printf("  Regressão     -> MAE, RMSE, Razão RMSE/MAE, MAPE\n");
    printf("  Classificação -> Acurácia, Precision, Recall, F1, Confusion Matrix\n");
    printf("\nEXEMPLOS:\n");
    printf("  asp_predict --model modelos/ForeC --file teste.csv\n");
    printf("  asp_predict --model modelos/ForeC --input \"0.5,0,0.16,0,0,0.5,0.48,0.47,0.5\"\n");
}
