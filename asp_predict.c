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
int argmax(float* arr, int n);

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
        if (strcmp(argv[i], "--model") == 0 && i+1 < argc)
            strncpy(caminho_modelo, argv[++i], 255);
        else if (strcmp(argv[i], "--input") == 0 && i+1 < argc)
            strncpy(entrada_str, argv[++i], 1023);
        else if (strcmp(argv[i], "--file") == 0 && i+1 < argc) {
            strncpy(arquivo_entrada, argv[++i], 255);
            modo_batch = 1;
        }
        else if (strcmp(argv[i], "--help") == 0) { mostrar_ajuda(); return 0; }
        else if (strcmp(argv[i], "--info") == 0 && i+1 < argc) {
            mostrar_config(argv[++i]); return 0;
        }
    }

    if (caminho_modelo[0] == '\0') {
        printf("❌ ERRO: Especifique um modelo com --model\n");
        mostrar_ajuda(); return 1;
    }
    if (!modo_batch && entrada_str[0] == '\0') {
        printf("❌ ERRO: Especifique entrada com --input ou --file\n");
        mostrar_ajuda(); return 1;
    }

    // Carrega modelo
    printf("📂 Carregando modelo: %s\n", caminho_modelo);
    ASP_Rede* rede = asp_carregar(caminho_modelo);
    if (!rede) {
        printf("❌ ERRO: Não foi possível carregar o modelo\n");
        return 1;
    }
    printf("   ✅ Modelo carregado!\n");
    asp_info(rede);

    int n_features = rede->neuronios[0];
    int n_outputs  = rede->neuronios[rede->camadas - 1];

    // ==================== MODO SINGLE ====================
    if (!modo_batch) {
        printf("\n🔮 Previsão Single:\n   Entrada: %s\n", entrada_str);

        int tam;
        float* entrada = parse_entrada(entrada_str, &tam);
        if (!entrada) { printf("❌ ERRO: Entrada inválida\n"); asp_liberar(rede); return 1; }
        if (tam != n_features) {
            printf("❌ ERRO: Entrada tem %d valores, modelo espera %d\n", tam, n_features);
            free(entrada); asp_liberar(rede); return 1;
        }

        float* resultado = asp_prever(rede, entrada);
        printf("\n✅ RESULTADO:\n   ");
        for (int i = 0; i < rede->camadas; i++) {
            printf("%d", rede->neuronios[i]);
            if (i < rede->camadas-1) printf("→");
        }
        printf(" = ");

        if (n_outputs == 1) {
            printf("%.6f", resultado[0]);
            if (strcmp(rede->ativacao, "sigmoid") == 0)
                printf(" (%.1f%% chance)", resultado[0] * 100);
            else if (strcmp(rede->ativacao, "degrau") == 0)
                printf(" → %s", resultado[0] > 0.5 ? "CLASSE 1" : "CLASSE 0");
        } else {
            printf("[");
            for (int i = 0; i < n_outputs; i++) {
                printf("%.4f", resultado[i]);
                if (i < n_outputs-1) printf(", ");
            }
            printf("] → CLASSE %d", argmax(resultado, n_outputs));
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
            asp_liberar(rede); return 1;
        }

        char linha[1024];
        int linha_num = 0, amostra_num = 0;

        // --- métricas bin/regressão (n_outputs == 1) ---
        float soma_abs = 0, soma_sq = 0, soma_ape = 0;
        int n_metric = 0;
        int acertos_bin = 0, total_bin = 0;
        int tp = 0, tn = 0, fp = 0, fn = 0;

        // --- métricas multiclasse (n_outputs > 1) ---
        int** confusion = NULL;
        int total_mc = 0, acertos_mc = 0;
        int* per_class_n = NULL;  // quantas amostras reais de cada classe

        if (n_outputs > 1) {
            confusion = malloc(n_outputs * sizeof(int*));
            for (int i = 0; i < n_outputs; i++)
                confusion[i] = calloc(n_outputs, sizeof(int));
            per_class_n = calloc(n_outputs, sizeof(int));
        }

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

            // Conta tokens
            int total_tokens = 1;
            for (char* p = linha; *p; p++) if (*p == ',') total_tokens++;

            int tem_target = 0;
            if (total_tokens == n_features + n_outputs) tem_target = 1;
            else if (total_tokens != n_features) {
                printf("   %7s | ERRO: %d colunas (esperado %d features ou %d features+%d targets)\n",
                       "-", total_tokens, n_features, n_features, n_outputs);
                continue;
            }

            int parsed_n;
            float* all = parse_entrada(linha, &parsed_n);

            float* entrada = all;                       // primeiras n_features
            float* target  = tem_target ? (all + n_features) : NULL;

            amostra_num++;
            float* resultado = asp_prever(rede, entrada);

            printf("   %7d | ", amostra_num);
            if (n_features <= 5) {
                for (int i = 0; i < n_features; i++) {
                    printf("%.2f", entrada[i]);
                    if (i < n_features-1) printf(",");
                }
            } else {
                printf("[%d valores]", n_features);
            }
            printf(" → ");

            // ---------- SAÍDA ÚNICA (regressão/binário) ----------
            if (n_outputs == 1) {
                printf("%.4f", resultado[0]);

                if (tem_target) {
                    float target_real = target[0];
                    float erro = resultado[0] - target_real;
                    float abs_erro = fabsf(erro);

                    soma_abs += abs_erro;
                    soma_sq  += erro * erro;
                    if (fabsf(target_real) > 1e-6f)
                        soma_ape += abs_erro / fabsf(target_real);
                    n_metric++;

                    int pred_c = (resultado[0] > 0.5f) ? 1 : 0;
                    int real_c = (target_real  > 0.5f) ? 1 : 0;

                    if (pred_c == real_c) { printf(" ✅"); acertos_bin++; }
                    else                  { printf(" ❌ (real: %.4f)", target_real); }
                    total_bin++;

                    if      (pred_c == 1 && real_c == 1) tp++;
                    else if (pred_c == 0 && real_c == 0) tn++;
                    else if (pred_c == 1 && real_c == 0) fp++;
                    else                                 fn++;
                }
            }
            // ---------- MULTICLASSE ----------
            else {
                printf("[");
                for (int i = 0; i < n_outputs; i++) {
                    printf("%.4f", resultado[i]);
                    if (i < n_outputs-1) printf(",");
                }
                printf("]");

                int pred_class = argmax(resultado, n_outputs);
                printf(" → classe %d", pred_class);

                if (tem_target) {
                    int real_class = argmax(target, n_outputs);
                    if (pred_class == real_class) {
                        printf(" ✅"); acertos_mc++;
                    } else {
                        printf(" ❌ (real: classe %d)", real_class);
                    }
                    total_mc++;
                    confusion[real_class][pred_class]++;
                    per_class_n[real_class]++;
                }
            }
            printf("\n");
            free(all);
            free(resultado);
        }
        fclose(f);

        // ==================== MÉTRICAS ====================
        if (n_outputs == 1 && n_metric > 0) {
            // REGRESSÃO
            float mae  = soma_abs / n_metric;
            float rmse = sqrtf(soma_sq / n_metric);
            float mape = (soma_ape / n_metric) * 100.0f;

            printf("\n══════════════════════════════════════════════════\n");
            printf("📊 MÉTRICAS DE REGRESSÃO\n");
            printf("══════════════════════════════════════════════════\n");
            printf("   MAE  : %.6f\n", mae);
            printf("   RMSE : %.6f\n", rmse);
            printf("   Razão RMSE/MAE : %.2f\n", mae > 0 ? rmse / mae : 0.0f);
            printf("   MAPE : %.2f%%\n", mape);

            // CLASSIFICAÇÃO BINÁRIA
            float acc  = (float)acertos_bin / total_bin * 100.0f;
            float prec = (tp + fp) > 0 ? (float)tp / (tp + fp) * 100.0f : 0.0f;
            float rec  = (tp + fn) > 0 ? (float)tp / (tp + fn) * 100.0f : 0.0f;
            float f1   = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0.0f;

            printf("\n══════════════════════════════════════════════════\n");
            printf("📊 MÉTRICAS DE CLASSIFICAÇÃO (threshold > 0.5)\n");
            printf("══════════════════════════════════════════════════\n");
            printf("   Acurácia  : %d/%d = %.2f%%\n", acertos_bin, total_bin, acc);
            printf("   Precision : %.2f%%\n", prec);
            printf("   Recall    : %.2f%%\n", rec);
            printf("   F1-score  : %.2f%%\n", f1);
            printf("\n   Confusion Matrix:\n");
            printf("                    Predito 0   Predito 1\n");
            printf("   Real 0           %9d   %9d\n", tn, fp);
            printf("   Real 1           %9d   %9d\n", fn, tp);
            printf("\n══════════════════════════════════════════════════\n");
        }
        else if (n_outputs > 1 && total_mc > 0) {
            // MULTICLASSE
            float acc = (float)acertos_mc / total_mc * 100.0f;

            printf("\n══════════════════════════════════════════════════\n");
            printf("📊 MÉTRICAS DE CLASSIFICAÇÃO MULTICLASSE (%d classes)\n", n_outputs);
            printf("══════════════════════════════════════════════════\n");
            printf("   Acurácia  : %d/%d = %.2f%%\n", acertos_mc, total_mc, acc);

            // Per-class
            printf("\n   Por classe:\n");
            float macro_prec = 0, macro_rec = 0, macro_f1 = 0;
            int n_classes_present = 0;

            for (int c = 0; c < n_outputs; c++) {
                int tp_c = confusion[c][c];
                int fp_c = 0, fn_c = 0;
                for (int j = 0; j < n_outputs; j++) {
                    if (j != c) {
                        fp_c += confusion[j][c];
                        fn_c += confusion[c][j];
                    }
                }
                float p_c = (tp_c + fp_c) > 0 ? (float)tp_c / (tp_c + fp_c) * 100.0f : 0.0f;
                float r_c = (tp_c + fn_c) > 0 ? (float)tp_c / (tp_c + fn_c) * 100.0f : 0.0f;
                float f_c = (p_c + r_c) > 0 ? 2 * p_c * r_c / (p_c + r_c) : 0.0f;

                printf("     Classe %d: prec %6.2f%%  rec %6.2f%%  F1 %6.2f%%  (n=%d)\n",
                       c, p_c, r_c, f_c, per_class_n[c]);

                if (per_class_n[c] > 0) {
                    macro_prec += p_c;
                    macro_rec  += r_c;
                    macro_f1   += f_c;
                    n_classes_present++;
                }
            }
            if (n_classes_present > 0) {
                macro_prec /= n_classes_present;
                macro_rec  /= n_classes_present;
                macro_f1   /= n_classes_present;
                printf("\n   Macro avg:\n");
                printf("     Precision : %.2f%%\n", macro_prec);
                printf("     Recall    : %.2f%%\n", macro_rec);
                printf("     F1-score  : %.2f%%\n", macro_f1);
            }

            // Confusion matrix
            printf("\n   Confusion Matrix (real × predito):\n");
            printf("                    ");
            for (int j = 0; j < n_outputs; j++) printf("Pred %-3d ", j);
            printf("\n");
            for (int i = 0; i < n_outputs; i++) {
                printf("   Real %-3d         ", i);
                for (int j = 0; j < n_outputs; j++) {
                    printf("%-8d", confusion[i][j]);
                }
                printf("\n");
            }
            printf("\n══════════════════════════════════════════════════\n");
        }
        else {
            printf("\n📊 (sem target real — modo predição pura)\n");
        }

        // Cleanup multiclass
        if (confusion) {
            for (int i = 0; i < n_outputs; i++) free(confusion[i]);
            free(confusion);
        }
        if (per_class_n) free(per_class_n);
    }

    asp_liberar(rede);
    printf("\n✅ INFERÊNCIA CONCLUÍDA!\n\n");
    return 0;
}

// ==================== AUXILIARES ====================
int argmax(float* arr, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (arr[i] > arr[best]) best = i;
    return best;
}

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
    printf("USO: asp_predict --model PASTA [OPÇÕES]\n\n");
    printf("OPÇÕES:\n");
    printf("  --model PASTA    Pasta do modelo (OBRIGATÓRIO)\n");
    printf("  --input VALORES  Entrada para 1 previsão (ex: \"1,2,3\")\n");
    printf("  --file ARQUIVO   CSV com múltiplas entradas\n");
    printf("  --info PASTA     Mostra config do modelo\n");
    printf("  --help           Ajuda\n\n");
    printf("FORMATO DO CSV:\n");
    printf("  Regressão/binário (saída única):\n");
    printf("    feat1,...,featN[,target]\n");
    printf("  Multiclasse (saída N):\n");
    printf("    feat1,...,featN,target_0,...,target_N-1   (one-hot opcional)\n");
    printf("  Sem targets → só mostra previsões\n\n");
    printf("MÉTRICAS:\n");
    printf("  Saída única: regressão (MAE/RMSE/MAPE) + classificação binária\n");
    printf("  Multiclasse: acurácia, per-class P/R/F1, macro avg, confusion N×N\n");
}
