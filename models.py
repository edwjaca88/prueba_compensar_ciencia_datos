import pandas as pd
import numpy as np
import nltk
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

class RecommendationSystem:
    """Sistema de recomendaciones híbrido simplificado"""
    
    def __init__(self, config):
        self.config = config
        
        # Motores
        self.cf_engine = CollaborativeFilteringEngine(config)
        self.cb_engine = ContentBasedEngine(config)
        self.pop_engine = PopularityEngine(config)
        
        # Estado del sistema
        self.is_trained = False
        self.data = {}
        
    def load_data(self, data_path="data/"):
        """Carga los datos desde CSV"""
        print("📊 Cargando datos...")
        
        self.data['users'] = pd.read_csv(f"{data_path}users.csv")
        self.data['products'] = pd.read_csv(f"{data_path}products.csv",sep=';')
        self.data['interactions'] = pd.read_csv(f"{data_path}interactions.csv")
        
        print(f"✅ Datos cargados: {len(self.data['users'])} usuarios, {len(self.data['products'])} productos, {len(self.data['interactions'])} interacciones")
        
    def preprocess_data(self):
        """Preprocesa los datos"""
        print("🔧 Preprocesando datos...")
        
        # Convertir timestamp
        self.data['interactions']['timestamp'] = pd.to_datetime(self.data['interactions']['timestamp'])
        
        # Calcular pesos de interacciones
        def calculate_weight(row):
            base_weight = self.config['INTERACTION_WEIGHTS'][row['tipo_interaccion']]
            if row['tipo_interaccion'] == 'Valoracion' and pd.notna(row['rating']):
                rating_mult = self.config['RATING_MULTIPLIERS'][row['rating']]
                return base_weight * rating_mult
            return base_weight
        
        self.data['interactions']['weight'] = self.data['interactions'].apply(calculate_weight, axis=1)
        
        # Filtrar productos válidos
        valid_products = self.data['products'][
            (self.data['products']['stock_actual'] >= self.config['MIN_STOCK']) &
            (self.data['products']['rating_promedio'] >= self.config['MIN_RATING'])
        ]['product_id'].tolist()
        
        # Filtrar interacciones
        self.data['interactions_clean'] = self.data['interactions'][
            self.data['interactions']['product_id'].isin(valid_products)
        ].copy()
        
        # Crear matriz usuario-producto
        self.data['user_product_matrix'] = self.data['interactions_clean'].groupby(['user_id', 'product_id']).agg({
            'weight': 'sum',
            'timestamp': 'max'
        }).reset_index()
        
        print("✅ Datos preprocesados")
        
    def train(self):
        """Entrena todos los motores"""
        if not self.data:
            raise ValueError("Primero debe cargar los datos con load_data()")
            
        self.preprocess_data()
        
        print("🚀 Entrenando sistema de recomendaciones...")
        
        # Entrenar motores
        self.cf_engine.fit(self.data['user_product_matrix'])
        self.cb_engine.fit(self.data['products'], self.data['users'], self.data['interactions_clean'])
        self.pop_engine.fit(self.data['interactions_clean'], self.data['products'])
        
        self.is_trained = True
        print("✅ Sistema entrenado correctamente")
        
    def save_models(self, model_path="data/models/"):
        """Guarda los modelos entrenados"""
        if not self.is_trained:
            raise ValueError("El sistema debe estar entrenado primero")
            
        os.makedirs(model_path, exist_ok=True)
        
        # Guardar cada motor
        joblib.dump(self.cf_engine, f"{model_path}cf_engine.pkl")
        joblib.dump(self.cb_engine, f"{model_path}cb_engine.pkl") 
        joblib.dump(self.pop_engine, f"{model_path}pop_engine.pkl")
        
        # Guardar datos necesarios
        joblib.dump({
            'user_product_matrix': self.data['user_product_matrix'],
            'products': self.data['products'],
            'interactions_clean': self.data['interactions_clean']
        }, f"{model_path}processed_data.pkl")
        
        print(f"✅ Modelos guardados en {model_path}")
        
    def load_models(self, model_path="data/models/"):
        """Carga modelos pre-entrenados"""
        try:
            self.cf_engine = joblib.load(f"{model_path}cf_engine.pkl")
            self.cb_engine = joblib.load(f"{model_path}cb_engine.pkl")
            self.pop_engine = joblib.load(f"{model_path}pop_engine.pkl")
            
            self.data = joblib.load(f"{model_path}processed_data.pkl")
            
            self.is_trained = True
            print(f"✅ Modelos cargados desde {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error cargando modelos: {e}")
            return False
            
    def get_recommendations(self, user_id, n_recommendations=10):
        """Obtiene recomendaciones híbridas para un usuario"""
        if not self.is_trained:
            raise ValueError("El sistema debe estar entrenado primero")
            
        # Clasificar usuario por actividad
        user_interactions = self.data['user_product_matrix'][
            self.data['user_product_matrix']['user_id'] == user_id
        ]
        n_interactions = len(user_interactions)
        
        if n_interactions <= 2:
            user_type = 'new_user'
        elif n_interactions <= 5:
            user_type = 'low_activity'  
        elif n_interactions <= 10:
            user_type = 'medium_activity'
        else:
            user_type = 'high_activity'
            
        # Obtener pesos del ensemble
        weights = self.config['ENSEMBLE_WEIGHTS'][user_type]
        
        # Obtener scores de cada motor
        cb_scores = self.cb_engine.predict_for_user(user_id)
        pop_scores = self.pop_engine.predict_for_user()
        
        # Scores de CF (solo para usuarios con historial)
        cf_scores = {}
        if weights['cf'] > 0:
            user_history = user_interactions['product_id'].tolist()
            valid_products = self.data['products']['product_id'].tolist()
            unseen_products = [p for p in valid_products if p not in user_history]
            cf_raw_scores = self.cf_engine.predict_for_user(user_id, unseen_products)
            
            # Mapear por nombre de producto
            for product_id, score in cf_raw_scores.items():
                product_name = self.data['products'][
                    self.data['products']['product_id'] == product_id
                ]['name'].iloc[0]
                cf_scores[product_name] = score
        
        # Normalizar scores
        def normalize_scores(scores_dict):
            if not scores_dict:
                return {}
            values = [s['score'] if isinstance(s, dict) else s for s in scores_dict.values()]
            max_val, min_val = max(values) if values else 1, min(values) if values else 0
            if max_val == min_val:
                return {k: 0.5 for k in scores_dict.keys()}
            
            normalized = {}
            for k, v in scores_dict.items():
                score = v['score'] if isinstance(v, dict) else v
                normalized[k] = (score - min_val) / (max_val - min_val)
            return normalized
        
        cb_norm = normalize_scores(cb_scores)
        pop_norm = normalize_scores(pop_scores)
        cf_norm = normalize_scores(cf_scores)
        
        # Combinar scores
        final_scores = {}
        all_products = set(cb_norm.keys()) | set(pop_norm.keys()) | set(cf_norm.keys())
        
        for product_name in all_products:
            final_score = (
                weights['cb'] * cb_norm.get(product_name, 0) +
                weights['pop'] * pop_norm.get(product_name, 0) +
                weights['cf'] * cf_norm.get(product_name, 0)
            )
            
            # Obtener categoría del producto
            product_info = self.data['products'][
                self.data['products']['name'] == product_name
            ]
            if not product_info.empty:
                category = product_info.iloc[0]['category']
                final_scores[product_name] = {
                    'score': final_score,
                    'category': category,
                    'user_type': user_type
                }
        
        # Ordenar y retornar top N
        recommendations = sorted(final_scores.items(), key=lambda x: x[1]['score'], reverse=True)
        
        return [
            {
                'product_name': name,
                'category': data['category'],
                'score': round(data['score'], 3),
                'user_type': data['user_type']
            }
            for name, data in recommendations[:n_recommendations]
        ]


class CollaborativeFilteringEngine:
    """Motor de Collaborative Filtering"""
    
    def __init__(self, config):
        self.config = config
        self.svd = TruncatedSVD(n_components=config['SVD_FACTORS'], random_state=42)
        self.user_encoder = LabelEncoder()
        self.product_encoder = LabelEncoder()
        self.is_trained = False
        
    def fit(self, user_product_matrix):
        """Entrena el modelo CF"""
        print("🤝 Entrenando Collaborative Filtering...")
        
        # Encodear IDs
        matrix_df = user_product_matrix.copy()
        matrix_df['user_idx'] = self.user_encoder.fit_transform(matrix_df['user_id'])
        matrix_df['product_idx'] = self.product_encoder.fit_transform(matrix_df['product_id'])
        
        # Crear matriz sparse
        n_users = len(self.user_encoder.classes_)
        n_products = len(self.product_encoder.classes_)
        
        self.interaction_matrix = csr_matrix(
            (matrix_df['weight'], (matrix_df['user_idx'], matrix_df['product_idx'])),
            shape=(n_users, n_products)
        )
        
        # Aplicar SVD
        self.user_factors = self.svd.fit_transform(self.interaction_matrix)
        self.item_factors = self.svd.components_.T
        self.global_mean = matrix_df['weight'].mean()
        
        self.is_trained = True
        
    def predict_for_user(self, user_id, candidate_products=None):
        """Predice scores para un usuario"""
        try:
            user_idx = self.user_encoder.transform([user_id])[0]
        except ValueError:
            return {}
            
        if candidate_products is None:
            candidate_products = self.product_encoder.classes_
            
        scores = {}
        user_vector = self.user_factors[user_idx]
        
        for product_id in candidate_products:
            try:
                product_idx = self.product_encoder.transform([product_id])[0]
                item_vector = self.item_factors[product_idx]
                score = np.dot(user_vector, item_vector) + self.global_mean
                scores[product_id] = max(0, score)
            except ValueError:
                continue
                
        return scores


class ContentBasedEngine:
    """Motor Content-Based"""
    
    def __init__(self, config):
        self.config = config
        
        # Configurar TF-IDF
        try:
            spanish_stopwords = stopwords.words('spanish')
        except LookupError:
            nltk.download('stopwords')
            spanish_stopwords = stopwords.words('spanish')
            
        self.tfidf = TfidfVectorizer(
            max_features=config['TFIDF_MAX_FEATURES'],
            stop_words=spanish_stopwords,
            ngram_range=(1, 2),
            min_df=1,
            lowercase=True
        )
        
        self.is_trained = False
        
    def fit(self, products_df, users_df, interactions_df):
        """Entrena el motor content-based"""
        print("📝 Entrenando Content-Based...")
        
        # Crear productos únicos
        self.unique_products = products_df.groupby('name').apply(
            lambda x: x.loc[x['rating_promedio'].idxmax()]
        ).reset_index(drop=True)
        
        # Crear texto combinado
        self.unique_products['combined_text'] = (
            self.unique_products['name'].fillna('') + ' ' +
            self.unique_products['descripcion'].fillna('') + ' ' +
            self.unique_products['palabras_clave'].fillna('') + ' ' +
            self.unique_products['category'].fillna('')
        )
        
        # Vectorizar productos
        self.product_features = self.tfidf.fit_transform(self.unique_products['combined_text'])
        
        # Crear perfiles de usuario
        self.user_profiles = {}
        for _, user in users_df.iterrows():
            user_text = user['intereses'].replace(',', ' ') + ' ' + user['categoria_cliente']
            user_vector = self.tfidf.transform([user_text])
            self.user_profiles[user['user_id']] = user_vector
            
        self.is_trained = True
        
    def predict_for_user(self, user_id, top_k=50):
        """Predice scores content-based"""
        if user_id not in self.user_profiles:
            return {}
            
        user_vector = self.user_profiles[user_id]
        similarities = cosine_similarity(user_vector, self.product_features)[0]
        
        scores = {}
        for idx, similarity in enumerate(similarities):
            product = self.unique_products.iloc[idx]
            scores[product['name']] = {
                'score': similarity,
                'category': product['category']
            }
            
        # Retornar top_k
        top_products = sorted(scores.items(), key=lambda x: x[1]['score'], reverse=True)
        return dict(top_products[:top_k])


class PopularityEngine:
    """Motor de Popularidad"""
    
    def __init__(self, config):
        self.config = config
        self.is_trained = False
        
    def fit(self, interactions_df, products_df):
        """Calcula scores de popularidad"""
        print("🔥 Entrenando Popularity Engine...")
        
        # Agregar por nombre de producto
        product_popularity = interactions_df.merge(
            products_df[['product_id', 'name']], on='product_id'
        ).groupby('name').agg({
            'weight': ['sum', 'count'],
            'user_id': 'nunique'
        })
        
        product_popularity.columns = ['total_weight', 'total_interactions', 'unique_users']
        product_popularity = product_popularity.reset_index()
        
        # Score de popularidad
        product_popularity['popularity_score'] = (
            product_popularity['total_weight'] * 
            np.log1p(product_popularity['unique_users']) * 
            np.log1p(product_popularity['total_interactions'])
        )
        
        self.popularity_scores = dict(
            zip(product_popularity['name'], product_popularity['popularity_score'])
        )
        
        self.is_trained = True
        
    def predict_for_user(self, user_id=None):
        """Retorna scores de popularidad"""
        return {name: {'score': score, 'category': 'Popular'} 
                for name, score in self.popularity_scores.items()}