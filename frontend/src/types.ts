export type PageId = 'overview' | 'pipeline' | 'explorer'

export type SentimentLabel = 'Positif' | 'Netral' | 'Negatif'

export interface DistributionRow {
  Sentimen: SentimentLabel
  'Aktual (Data Uji)': number
  'Prediksi Model': number
}

export interface ClassMetric {
  Sentimen: SentimentLabel
  Precision: number
  Recall: number
  'F1-Score': number
}

export interface GridSearchRow {
  rank: number
  regParam: number
  elasticNetParam: number
  accuracy: number
}

export interface FeatureWeight {
  sentiment: SentimentLabel
  word: string
  coefficient: number
}

export interface SampleRow {
  actual_label: SentimentLabel
  text: string
  pred_label: SentimentLabel
  is_correct: boolean
}

export interface ConfusionRow {
  actual: SentimentLabel
  Positif: number
  Netral: number
  Negatif: number
}

export interface SummaryData {
  kpi: {
    raw_rows: number
    clean_rows: number
    accuracy: number
    f1_score: number
    best_params: string
  }
  distribusi: DistributionRow[]
  confusion_matrix: ConfusionRow[]
  evaluasi_kelas: ClassMetric[]
  gridsearch: GridSearchRow[]
  bobot_kata: FeatureWeight[]
  sampel: SampleRow[]
}

export interface HealthStatus {
  status: string
  hdfs_available: boolean
  tables_available: boolean
}

export interface PredictionResult {
  sentiment: SentimentLabel
  probabilities: Record<string, number>
}
