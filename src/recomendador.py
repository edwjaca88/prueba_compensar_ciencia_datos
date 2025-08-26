import pandas as pd
import numpy as np
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

class RecommendationConfig:
    """Configuración global del sistema de recomendaciones"""
    
    # Pesos por tipo de interacción
    INTERACTION_WEIGHTS = {
        'Compra': 5.0,
        'Valoracion': 3.0,
        'Comentario': 3.5,
        'Consulta': 1.5
    }
    
    # Multiplicadores por rating
    RATING_MULTIPLIERS = {
        5.0: 1.5, 4.0: 1.3, 3.0: 1.0, 2.0: 0.7, 1.0: 0.3
    }
    
    # Parámetros del sistema
    N_RECOMMENDATIONS = 10
    MIN_INTERACTIONS_FOR_CF = 3
    MAX_SAME_CATEGORY = 3
    
    # Filtros de negocio
    MIN_STOCK = 1
    MIN_RATING = 2.5


def preprocess_data(users_df, products_df, interactions_df):
    """
    Preprocesa los datos para el sistema de recomendaciones
    
    Args:
        users_df: DataFrame de usuarios
        products_df: DataFrame de productos
        interactions_df: DataFrame de interacciones
        
    Returns:
        tuple: (interactions_clean, user_product_matrix, valid_products)
    """
    # Convertir timestamp a datetime
    interactions_df['timestamp'] = pd.to_datetime(interactions_df['timestamp'])
    
    # Calcular pesos de interacciones
    def calculate_interaction_weight(row):
        base_weight = RecommendationConfig.INTERACTION_WEIGHTS[row['tipo_interaccion']]
        
        if row['tipo_interaccion'] == 'Valoracion' and pd.notna(row['rating']):
            rating_multiplier = RecommendationConfig.RATING_MULTIPLIERS[row['rating']]
            return base_weight * rating_multiplier
        
        return base_weight
    
    interactions_df['interaction_weight'] = interactions_df.apply(calculate_interaction_weight, axis=1)
    
    # Filtrar productos válidos
    valid_products = products_df[
        (products_df['stock_actual'] >= RecommendationConfig.MIN_STOCK) &
        (products_df['rating_promedio'] >= RecommendationConfig.MIN_RATING)
    ]['product_id'].tolist()
    
    # Filtrar interacciones
    interactions_clean = interactions_df[
        interactions_df['product_id'].isin(valid_products)
    ].copy()
    
    # Agregar interacciones por usuario-producto
    user_product_matrix = interactions_clean.groupby(['user_id', 'product_id']).agg({
        'interaction_weight': 'sum',
        'timestamp': 'max'
    }).reset_index()
    
    return interactions_clean, user_product_matrix, valid_products


class CollaborativeFilteringEngine:
    """Motor de Collaborative Filtering usando Matrix Factorization"""
    
    def __init__(self, n_factors=100, random_state=42):
        self.n_factors = n_factors
        self.svd = TruncatedSVD(n_components=n_factors, random_state=random_state)
        self.user_encoder = LabelEncoder()
        self.product_encoder = LabelEncoder()
        self.user_factors = None
        self.item_factors = None
        self.global_mean = None
        
    def fit(self, user_product_matrix):
        """Entrena el modelo collaborative filtering"""
        # Encodear IDs
        user_product_matrix['user_idx'] = self.user_encoder.fit_transform(user_product_matrix['user_id'])
        user_product_matrix['product_idx'] = self.product_encoder.fit_transform(user_product_matrix['product_id'])
        
        # Crear matriz sparse
        n_users = len(self.user_encoder.classes_)
        n_products = len(self.product_encoder.classes_)
        
        self.interaction_matrix = csr_matrix(
            (user_product_matrix['interaction_weight'], 
             (user_product_matrix['user_idx'], user_product_matrix['product_idx'])),
            shape=(n_users, n_products)
        )
        
        # Aplicar SVD
        self.user_factors = self.svd.fit_transform(self.interaction_matrix)
        self.item_factors = self.svd.components_.T
        self.global_mean = user_product_matrix['interaction_weight'].mean()
        
        return self
    
    def predict_for_user(self, user_id, candidate_products=None):
        """Genera scores colaborativos para un usuario"""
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
    """Motor Content-Based usando TF-IDF y similitud coseno"""
    
    def __init__(self):
        # Descargar stopwords si es necesario
        try:
            spanish_stopwords = stopwords.words('spanish')
        except LookupError:
            nltk.download('stopwords')
            spanish_stopwords = stopwords.words('spanish')
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000, 
            stop_words=spanish_stopwords,
            ngram_range=(1, 2),
            min_df=1,
            lowercase=True
        )
        self.product_features = None
        self.user_profiles = None
        self.unique_products = None
        
    def fit(self, products_df, users_df, interactions_clean):
        """Entrena el motor content-based"""
        # Crear productos únicos (mejor rated de cada nombre)
        self.unique_products = products_df.groupby('name').apply(
            lambda x: x.loc[x['rating_promedio'].idxmax()]
        ).reset_index(drop=True)
        
        # Crear features combinadas
        self.unique_products['combined_text'] = (
            self.unique_products['name'].fillna('') + ' ' +
            self.unique_products['descripcion'].fillna('') + ' ' +
            self.unique_products['palabras_clave'].fillna('') + ' ' +
            self.unique_products['category'].fillna('')
        )
        
        # Vectorizar texto
        self.product_features = self.tfidf_vectorizer.fit_transform(self.unique_products['combined_text'])
        
        # Crear perfiles de usuario
        self.user_profiles = {}
        users_clean = users_df.drop_duplicates(subset=['user_id'])
        
        for _, user in users_clean.iterrows():
            user_text = user['intereses'].replace(',', ' ') + ' ' + user['categoria_cliente']
            user_vector = self.tfidf_vectorizer.transform([user_text])
            self.user_profiles[user['user_id']] = user_vector
        
        return self
    
    def predict_for_user(self, user_id, top_k=10):
        """Genera scores content-based para un usuario"""
        if user_id not in self.user_profiles:
            return {}
        
        user_vector = self.user_profiles[user_id]
        scores = {}
        
        for idx, row in self.unique_products.iterrows():
            product_vector = self.product_features[idx]
            similarity = cosine_similarity(user_vector, product_vector)[0][0]
            scores[row['name']] = {
                'score': similarity,
                'product_id': row['product_id'],
                'category': row['category']
            }
        
        return scores


class PopularityEngine:
    """Motor de popularidad basado en interacciones ponderadas"""
    
    def __init__(self):
        self.popularity_scores = {}
        
    def fit(self, interactions_clean, users_df, products_df):
        """Calcula popularity scores globales"""
        # Agregar por nombre de producto
        product_popularity = interactions_clean.merge(
            products_df[['product_id', 'name']], on='product_id'
        ).groupby('name').agg({
            'interaction_weight': ['sum', 'count'],
            'user_id': 'nunique'
        }).round(2)
        
        product_popularity.columns = ['total_weight', 'total_interactions', 'unique_users']
        product_popularity = product_popularity.reset_index()
        
        # Score de popularidad ponderado
        product_popularity['popularity_score'] = (
            product_popularity['total_weight'] * 
            np.log1p(product_popularity['unique_users']) * 
            np.log1p(product_popularity['total_interactions'])
        )
        
        self.popularity_scores = dict(
            zip(product_popularity['name'], product_popularity['popularity_score'])
        )
        
        return self
    
    def predict_for_user(self, user_id=None):
        """Retorna popularity scores"""
        return {name: {'score': score, 'category': 'Popular'} 
                for name, score in self.popularity_scores.items()}


class HybridRecommendationEngine:
    """Motor híbrido que combina CF, Content-Based y Popularity"""
    
    def __init__(self, cf_engine, cb_engine, pop_engine):
        self.cf_engine = cf_engine
        self.cb_engine = cb_engine
        self.pop_engine = pop_engine
        
        # Pesos según actividad del usuario
        self.ensemble_weights = {
            'new_user': {'cf': 0.0, 'cb': 0.7, 'pop': 0.3},
            'low_activity': {'cf': 0.4, 'cb': 0.5, 'pop': 0.1},
            'medium_activity': {'cf': 0.6, 'cb': 0.3, 'pop': 0.1},
            'high_activity': {'cf': 0.75, 'cb': 0.2, 'pop': 0.05}
        }
    
    def classify_user_activity(self, user_id, user_product_matrix):
        """Clasifica usuario según su actividad"""
        user_interactions = user_product_matrix[
            user_product_matrix['user_id'] == user_id
        ]
        n_interactions = len(user_interactions)
        
        if n_interactions <= 2:
            return 'new_user'
        elif n_interactions <= 5:
            return 'low_activity'
        elif n_interactions <= 10:
            return 'medium_activity'
        else:
            return 'high_activity'
    
    def get_recommendations(self, user_id, user_product_matrix, products_df, valid_products, n_recommendations=10):
        """Genera recomendaciones híbridas"""
        # Clasificar usuario
        user_type = self.classify_user_activity(user_id, user_product_matrix)
        weights = self.ensemble_weights[user_type]
        
        # Obtener scores de cada motor
        cb_scores = self.cb_engine.predict_for_user(user_id)
        pop_scores = self.pop_engine.predict_for_user(user_id)
        
        # CF scores si aplica
        cf_scores = {}
        if weights['cf'] > 0:
            user_history = user_product_matrix[
                user_product_matrix['user_id'] == user_id
            ]['product_id'].tolist()
            unseen_products = [p for p in valid_products if p not in user_history]
            cf_raw_scores = self.cf_engine.predict_for_user(user_id, unseen_products)
            
            # Mapear por nombre
            for product_id, score in cf_raw_scores.items():
                product_name = products_df[products_df['product_id'] == product_id]['name'].iloc[0]
                if product_name not in cf_scores or cf_scores[product_name] < score:
                    cf_scores[product_name] = score
        
        # Normalizar scores
        def normalize_scores(scores_dict):
            if not scores_dict:
                return {}
            values = [s['score'] if isinstance(s, dict) else s for s in scores_dict.values()]
            max_val, min_val = max(values), min(values)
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
            
            product_info = products_df[products_df['name'] == product_name].iloc[0]
            final_scores[product_name] = {
                'score': final_score,
                'category': product_info['category'],
                'user_type': user_type
            }
        
        # Retornar top N
        recommendations = sorted(final_scores.items(), key=lambda x: x[1]['score'], reverse=True)
        return recommendations[:n_recommendations]


class ProductRecommendationSystem:
    """Sistema completo de recomendaciones para producción"""
    
    def __init__(self):
        self.cf_engine = None
        self.cb_engine = None  
        self.pop_engine = None
        self.hybrid_engine = None
        self.is_trained = False
        self.interactions_clean = None
        self.user_product_matrix = None
        self.valid_products = None
        self.products_df = None
        
    def train(self, users_df, products_df, interactions_df):
        """Entrena todos los motores del sistema"""
        print("Entrenando Sistema de Recomendaciones...")
        
        # Preprocesar datos
        self.interactions_clean, self.user_product_matrix, self.valid_products = preprocess_data(
            users_df, products_df, interactions_df
        )
        self.products_df = products_df
        
        # Entrenar motores
        print("Entrenando Collaborative Filtering...")
        self.cf_engine = CollaborativeFilteringEngine(n_factors=50)
        self.cf_engine.fit(self.user_product_matrix)
        
        print("Entrenando Content-Based...")
        self.cb_engine = ContentBasedEngine()
        self.cb_engine.fit(products_df, users_df, self.interactions_clean)
        
        print("Entrenando Popularity Engine...")
        self.pop_engine = PopularityEngine()
        self.pop_engine.fit(self.interactions_clean, users_df, products_df)
        
        # Crear motor híbrido
        self.hybrid_engine = HybridRecommendationEngine(
            self.cf_engine, self.cb_engine, self.pop_engine
        )
        
        self.is_trained = True
        print("Sistema entrenado correctamente")
        return self
    
    def recommend(self, user_id, n_recommendations=10):
        """Genera recomendaciones para un usuario"""
        if not self.is_trained:
            raise ValueError("El sistema debe ser entrenado primero")
            
        recommendations = self.hybrid_engine.get_recommendations(
            user_id, self.user_product_matrix, self.products_df, 
            self.valid_products, n_recommendations
        )
        
        return [
            {
                'product_name': name,
                'category': data['category'], 
                'score': round(data['score'], 3),
                'user_type': data['user_type']
            }
            for name, data in recommendations
        ]


class ProductionRecommendationAPI:
    """API de recomendaciones lista para producción"""
    
    def __init__(self):
        self.system = ProductRecommendationSystem()
        
    def train_system(self, users_df, products_df, interactions_df):
        """Entrena el sistema completo"""
        return self.system.train(users_df, products_df, interactions_df)
    
    def get_recommendations(self, user_id, n_recommendations=10, include_details=False):
        """
        Obtiene recomendaciones para un usuario
        
        Args:
            user_id (int): ID del usuario
            n_recommendations (int): Número de recomendaciones
            include_details (bool): Si incluir detalles de scoring
            
        Returns:
            list: Lista de recomendaciones
        """
        try:
            recommendations = self.system.recommend(user_id, n_recommendations)
            
            if not include_details:
                return [
                    {
                        'product_name': r['product_name'],
                        'category': r['category'],
                        'score': r['score']
                    }
                    for r in recommendations
                ]
            return recommendations
            
        except Exception as e:
            return {'error': f'Error generando recomendaciones: {str(e)}'}
    
    def get_system_stats(self):
        """Retorna estadísticas del sistema"""
        return {
            'status': 'trained' if self.system.is_trained else 'not_trained',
            'engines': ['collaborative_filtering', 'content_based', 'popularity'],
            'ensemble_strategy': 'adaptive_by_user_activity'
        }


def main():
    """Función principal para testing"""
    
    # Ejemplo de uso
    print("Sistema de Recomendaciones Híbrido")
    print("==================================")
    
    # Cargar datos (ejemplo)
    users_df = pd.read_csv('../data/users.csv')
    products_df = pd.read_csv('../data/products.csv')  
    interactions_df = pd.read_csv('../data/interactions.csv')
    
    # Crear API
    rec_api = ProductionRecommendationAPI()
    rec_api.train_system(users_df, products_df, interactions_df)
    
    # Obtener recomendaciones
    recommendations = rec_api.get_recommendations(user_id=1, n_recommendations=5)
    print(f"Recomendaciones: {recommendations}")


if __name__ == "__main__":
    main()