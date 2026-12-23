#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <sys/stat.h>
#include "src/core/asp.h"
#include "src/data/data.h"

// ==================== ESTRUTURAS ====================
typedef struct {
    char csv[256];
    char nome_modelo[256];
    int camadas;
    int* neuronios;
    int epocas;
    float taxa;
    char ativacao[20];
    int tem_cabecalho;
} ConfigTreino;

// ==================== CLI ====================
ConfigTreino parse_args(int argc, char** argv) {
    ConfigTreino cfg = {0};
    strcpy(cfg.ativacao, "sigmoid");
    cfg.epocas = 1000;
    cfg.taxa = 0.01f;
    cfg.tem_cabecalho = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--csv") == 0 && i+1 < argc)
            strncpy(cfg.csv, argv[++i], 255);
        else if (strcmp(argv[i], "--nome") == 0 && i+1 < argc)
            strncpy(cfg.nome_modelo, argv[++i], 255);
        else if (strcmp(argv[i], "--layers") == 0 && i+1 < argc) {
            char* token = strtok(argv[++i], ",");
            int temp[10];
            cfg.camadas = 0;
            while (token && cfg.camadas < 10) {
                temp[cfg.camadas++] = atoi(token);
                token = strtok(NULL, ",");
            }
            if (cfg.camadas > 0) {
                cfg.neuronios = malloc(cfg.camadas * sizeof(int));
                memcpy(cfg.neuronios, temp, cfg.camadas * sizeof(int));
            }
        }
        else if (strcmp(argv[i], "--epochs") == 0 && i+1 < argc)
            cfg.epocas = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i+1 < argc)
            cfg.taxa = atof(argv[++i]);
        else if (strcmp(argv[i], "--activation") == 0 && i+1 < argc)
            strncpy(cfg.ativacao, argv[++i], 19);
        else if (strcmp(argv[i], "--no-header") == 0)
            cfg.tem_cabecalho = 0;
        else if (strcmp(argv[i], "--help") == 0) {
            printf("USO: asp_train --csv dados.csv --layers 8,4,1 [OPÇÕES]\n\n");
            printf("OPÇÕES:\n");
            printf("  --csv CAMINHO     CSV (OBRIGATÓRIO)\n");
            printf("  --layers n,n,n    Arquitetura (OBRIGATÓRIO, ex: 8,4,1)\n");
            printf("  --nome NOME       Nome do modelo\n");
            printf("  --epochs N        Épocas (padrão: 1000)\n");
            printf("  --lr VALOR        Taxa (padrão: 0.01)\n");
            printf("  --activation NOME sigmoid|degrau|relu\n");
            printf("  --no-header       CSV sem cabeçalho\n");
            printf("  --help            Ajuda\n\n");
            printf("DIMENSÕES:\n");
            printf("  A arch é a verdade. O CSV DEVE bater exatamente:\n");
            printf("  - nº de features do CSV == layers[0]\n");
            printf("  - nº de targets do CSV  == layers[último]\n");
            printf("  O loader usa layers[último] para saber quantas colunas\n");
            printf("  finais do CSV são target (as demais são features).\n");
            exit(0);
        }
    }

    if (cfg.nome_modelo[0] == '\0') {
        time_t t = time(NULL);
        struct tm tm = *localtime(&t);
        sprintf(cfg.nome_modelo, "modelo_%04d%02d%02d_%02d%02d%02d",
                tm.tm_year+1900, tm.tm_mon+1, tm.tm_mday,
                tm.tm_hour, tm.tm_min, tm.tm_sec);
    }
    return cfg;
}

// ==================== VALIDAÇÃO ====================
int validar_config(ConfigTreino* cfg) {
    int ok = 1;

    if (cfg->csv[0] == '\0') {
        printf("❌ ERRO: Especifique um CSV com --csv\n");
        ok = 0;
    }

    if (cfg->camadas <= 0 || cfg->neuronios == NULL) {
        printf("❌ ERRO: Especifique a arquitetura com --layers\n");
        printf("   Exemplo: --layers 8,16,8,1\n");
        ok = 0;
    } else if (cfg->camadas < 2) {
        printf("❌ ERRO: --layers precisa ter no mínimo 2 camadas (entrada + saída)\n");
        printf("   Recebido: %d camada(s)\n", cfg->camadas);
        ok = 0;
    }

    return ok ? 0 : -1;
}

// ==================== VALIDAÇÃO DE DIMENSÕES ====================
int validar_dimensoes(Dataset* dados, int* arquitetura, int num_camadas) {
    int expected_in  = arquitetura[0];
    int expected_out = arquitetura[num_camadas - 1];
    int ok = 1;

    if (dados->features != expected_in) {
        printf("\n❌ ERRO: dimensão de ENTRADA incompatível\n");
        printf("   CSV tem   : %d feature(s)\n", dados->features);
        printf("   Arch pede : %d neurônio(s) na 1ª camada\n", expected_in);
        printf("   → Use --layers %d,... ou corrija o CSV\n", dados->features);
        ok = 0;
    }

    if (dados->outputs != expected_out) {
        printf("\n❌ ERRO: dimensão de SAÍDA incompatível\n");
        printf("   CSV tem   : %d coluna(s) de target\n", dados->outputs);
        printf("   Arch pede : %d neurônio(s) na última camada\n", expected_out);
        printf("   → Use --layers ...,%d ou corrija o CSV\n", dados->outputs);
        ok = 0;
    }

    return ok ? 0 : -1;
}

// ==================== LOG ====================
void gerar_log_treino(const char* pasta, ConfigTreino* cfg, Dataset* dados, float erro_final) {
    char log_path[512];
    sprintf(log_path, "%s/treino.log", pasta);
    FILE* log = fopen(log_path, "w");
    if (!log) return;

    fprintf(log, "=== LOG DE TREINO ASP ===\n");
    fprintf(log, "Data: %s %s\n\n", __DATE__, __TIME__);
    fprintf(log, "CONFIGURAÇÃO:\n");
    fprintf(log, "  Modelo: %s\n", cfg->nome_modelo);
    fprintf(log, "  CSV: %s\n", cfg->csv);
    fprintf(log, "  Amostras: %d\n", dados->samples);
    fprintf(log, "  Features: %d\n", dados->features);
    fprintf(log, "  Saídas: %d\n", dados->outputs);
    fprintf(log, "  Cabeçalho: %s\n", cfg->tem_cabecalho ? "sim" : "não");

    fprintf(log, "  Arquitetura: [");
    for (int i = 0; i < cfg->camadas; i++) {
        fprintf(log, "%d", cfg->neuronios[i]);
        if (i < cfg->camadas-1) fprintf(log, "->");
    }
    fprintf(log, "]\n");

    fprintf(log, "  Ativação: %s\n", cfg->ativacao);
    fprintf(log, "  Épocas: %d\n", cfg->epocas);
    fprintf(log, "  Taxa: %.4f\n", cfg->taxa);
    fprintf(log, "\nRESULTADOS:\n  MSE final: %.6f\n", erro_final);
    fclose(log);
}

// ==================== MAIN ====================
int main(int argc, char** argv) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════╗\n");
    printf("║            ASP - ADAPTIVE SYSTEM PHILOSOPHY      ║\n");
    printf("║               Sistema de Treino MLP              ║\n");
    printf("╚══════════════════════════════════════════════════╝\n\n");

    ConfigTreino config = parse_args(argc, argv);

    // ---- VALIDAÇÃO: --csv e --layers obrigatórios ----
    if (validar_config(&config) != 0) {
        if (config.neuronios) free(config.neuronios);
        return 1;
    }

    printf("📁 Configuração:\n");
    printf("   CSV: %s\n", config.csv);
    printf("   Modelo: %s\n", config.nome_modelo);
    printf("   Épocas: %d\n", config.epocas);
    printf("   Ativação: %s\n", config.ativacao);
    printf("   Arquitetura: [");
    for (int i = 0; i < config.camadas; i++) {
        printf("%d", config.neuronios[i]);
        if (i < config.camadas-1) printf("→");
    }
    printf("]\n\n");

    // ---- n_outputs vem da arch ----
    int n_outputs_esperado = config.neuronios[config.camadas - 1];

    // Carrega (loader usa n_outputs pra dividir features/targets)
    printf("📊 Carregando dados...\n");
    Dataset dados = carregar_csv(config.csv, config.tem_cabecalho, n_outputs_esperado);
    if (dados.samples == 0) {
        printf("❌ ERRO: Nenhum dado carregado\n");
        free(config.neuronios);
        return 1;
    }
    printf("   ✅ %d amostras\n", dados.samples);
    printf("   ✅ %d features, %d saída(s)\n", dados.features, dados.outputs);

    // ---- VALIDAÇÃO ESTRITA: arch manda ----
    if (validar_dimensoes(&dados, config.neuronios, config.camadas) != 0) {
        printf("\n❌ Treino abortado: dimensões incompatíveis.\n\n");
        liberar_dataset(&dados);
        free(config.neuronios);
        return 1;
    }

    // Cria rede
    printf("\n🧠 Criando rede neural...\n");
    ASP_Rede* rede = asp_criar(config.camadas, config.neuronios, config.ativacao);
    rede->taxa = config.taxa;
    asp_info(rede);

    // Treina
    printf("\n🔥 Iniciando treino...\n");
    printf("   Progresso:\n");

    clock_t inicio = clock();
    asp_treinar(rede, dados.X, dados.y, dados.samples, config.epocas);
    clock_t fim = clock();

    double tempo = (double)(fim - inicio) / CLOCKS_PER_SEC;
    printf("\n   ⏱️  Tempo: %.2f s\n", tempo);

    // Salva
    char caminho_pasta[512];
    sprintf(caminho_pasta, "modelos/%s", config.nome_modelo);
    mkdir("modelos", 0755);
    mkdir(caminho_pasta, 0755);

    printf("\n💾 Salvando modelo...\n");
    if (asp_salvar(rede, caminho_pasta)) {
        printf("   ✅ Pasta: %s/\n", caminho_pasta);
    } else {
        printf("❌ ERRO ao salvar\n");
    }

    // Teste rápido
    printf("\n🧪 Teste rápido:\n");
    float* predicao = asp_prever(rede, dados.X[0]);
    int n_out = rede->neuronios[rede->camadas - 1];

    if (n_out == 1) {
        printf("   Primeira amostra -> Previsto: %.4f, Real: %.4f\n",
               predicao[0], dados.y[0][0]);
    } else {
        printf("   Primeira amostra -> Predição:");
        for (int i = 0; i < n_out; i++) printf(" %.4f", predicao[i]);
        printf("\n   Real:");
        for (int i = 0; i < n_out; i++) printf(" %.4f", dados.y[0][i]);
        printf("\n");
    }
    free(predicao);

    gerar_log_treino(caminho_pasta, &config, &dados, 0.0f);

    liberar_dataset(&dados);
    asp_liberar(rede);
    free(config.neuronios);

    printf("\n══════════════════════════════════════════════════\n");
    printf("✅ TREINO CONCLUÍDO!\n");
    printf("📂 modelos/%s/\n", config.nome_modelo);
    printf("══════════════════════════════════════════════════\n\n");
    return 0;
}
