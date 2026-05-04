"""
MiroFish Adapter - Integración con motor de simulación multi-agente

Este adapter conecta ACGE con MiroFish para ejecutar simulaciones
de escenarios de mercado usando múltiples agentes especializados.

Referencia: https://github.com/mirofish-ai/mirofish
License: AGPL-3.0 (ejecutar como microservicio externo)
"""
from typing import List, Dict, Optional, AsyncGenerator
from datetime import datetime
import asyncio
import json
from pydantic import BaseModel, Field

from interfaces.simulation import SimulationEngine, SimulationHypothesis, MarketState, KGSubgraph


class MiroFishConfig(BaseModel):
    """Configuración para el adapter de MiroFish."""
    api_key: str
    base_url: str = "http://localhost:5001"
    default_model: str = "qwen-plus"
    max_agents: int = 200
    timeout_seconds: int = 300
    max_rounds: int = 40
    god_view_enabled: bool = True
    

class FinancialPersona(BaseModel):
    """Definición de persona financiera para agentes."""
    role: str
    traits: List[str]
    focus: str
    risk_tolerance: str = "medium"  # "low", "medium", "high"
    specialty: Optional[str] = None


class MiroFishReport(BaseModel):
    """Reporte estructurado desde MiroFish."""
    summary: str
    hypotheses: List[dict]
    agent_interactions: List[dict]
    consensus_score: float
    dissenting_views: List[dict]
    confidence_distribution: dict
    metadata: dict


class MiroFishAdapter(SimulationEngine):
    """
    Adapter para integrar MiroFish como backend de simulación multi-agente.
    
    Implementa el patrón Adapter para mantener interoperabilidad
    con otros motores de simulación futuros.
    """
    
    def __init__(self, config: Optional[MiroFishConfig] = None):
        if not config:
            raise ValueError(
                "MiroFishConfig es requerida. Debe incluir api_key y base_url."
            )
        
        self.config = config
        self._client = None
        self._is_connected = False
        
        # Personas financieras predefinidas
        self.financial_personas: Dict[str, FinancialPersona] = {
            "macro_analyst": FinancialPersona(
                role="Macro Analyst",
                traits=["cautious", "data-driven", "fundamentals-focused"],
                focus="macro_indicators",
                risk_tolerance="low",
                specialty="economic_cycles",
            ),
            "quant_trader": FinancialPersona(
                role="Quantitative Trader",
                traits=["aggressive", "pattern-seeking", "momentum-aware"],
                focus="technical_signals",
                risk_tolerance="high",
                specialty="statistical_arbitrage",
            ),
            "risk_manager": FinancialPersona(
                role="Risk Manager",
                traits=["conservative", "tail-risk-aware", "scenario-planning"],
                focus="downside_scenarios",
                risk_tolerance="low",
                specialty="var_cvar",
            ),
            "sentiment_analyst": FinancialPersona(
                role="Sentiment Analyst",
                traits=["empathetic", "news-sensitive", "social-media-savvy"],
                focus="social_signals",
                risk_tolerance="medium",
                specialty="nlp_sentiment",
            ),
            "on_chain_analyst": FinancialPersona(
                role="On-Chain Analyst",
                traits=["detail-oriented", "blockchain-native", "whale-tracker"],
                focus="blockchain_metrics",
                risk_tolerance="medium",
                specialty="crypto_flows",
            ),
            "derivatives_expert": FinancialPersona(
                role="Derivatives Expert",
                traits=["options-focused", "volatility-aware", "hedging-strategist"],
                focus="options_flow",
                risk_tolerance="high",
                specialty="volatility_surface",
            ),
        }
        
        # Calibrador de confianza (se inicializará en Phase 2)
        self.calibrator = None
    
    async def connect(self):
        """Establece conexión con el servicio MiroFish."""
        try:
            # Import diferido para evitar dependencias si no se usa
            from aiohttp import ClientSession
            
            self._client = ClientSession(
                base_url=self.config.base_url,
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=asyncio.ClientTimeout(total=self.config.timeout_seconds),
            )
            
            # Verificar conectividad
            async with self._client.get("/health") as response:
                if response.status == 200:
                    self._is_connected = True
                else:
                    raise RuntimeError(f"MiroFish health check failed: {response.status}")
                    
        except ImportError:
            raise RuntimeError("aiohttp no está instalado. Ejecuta: pip install aiohttp")
        except Exception as e:
            raise ConnectionError(f"No se pudo conectar a MiroFish: {e}")
    
    async def disconnect(self):
        """Cierra la conexión con MiroFish."""
        if self._client:
            await self._client.close()
            self._is_connected = False
    
    async def run_simulation(
        self,
        query: str,
        graph_context: KGSubgraph,
        market_regime: MarketState,
        simulation_config: dict
    ) -> List[SimulationHypothesis]:
        """
        Ejecuta una simulación multi-agente usando MiroFish.
        
        Args:
            query: Consulta o escenario a simular
            graph_context: Subgrafo relevante del Compound KG
            market_regime: Estado actual del mercado
            simulation_config: Configuración de la simulación
            
        Returns:
            Lista de hipótesis calibradas con confianza
        """
        if not self._is_connected:
            await self.connect()
        
        # 1. Preparar seed document desde subgrafo
        seed_doc = self._graph_to_seed_document(graph_context, market_regime)
        
        # 2. Configurar agentes financieros especializados
        agent_configs = self._build_financial_agent_configs(
            roles=simulation_config.get("agent_mix", ["macro_analyst", "quant_trader", "risk_manager"]),
            regime=market_regime
        )
        
        # 3. Ejecutar simulación con inyección de contexto de "vista de Dios"
        report = await self._execute_mirofish_simulation(
            seed=seed_doc,
            agents=agent_configs,
            prediction_query=query,
            god_view_variables={
                "current_regime": market_regime.regime_name,
                "volatility_level": market_regime.volatility_index,
                "liquidity_condition": market_regime.liquidity_condition,
            },
            max_rounds=simulation_config.get("max_rounds", self.config.max_rounds),
        )
        
        # 4. Parsear reporte a hipótesis estructuradas
        hypotheses = self._parse_report_to_hypotheses(report, graph_context)
        
        # 5. Calibrar confianza si hay calibrador disponible
        if self.calibrator:
            calibrated = [
                self.calibrator.calibrate(h, context_features={
                    "regime": market_regime.regime_name,
                    "volatility": market_regime.volatility_index,
                })
                for h in hypotheses
            ]
            return calibrated
        else:
            return hypotheses
    
    def _graph_to_seed_document(self, graph: KGSubgraph, regime: MarketState) -> str:
        """Convierte subgrafo tipado a documento seed legible para MiroFish."""
        patterns = graph.extract_predictive_patterns(
            max_hops=3,
            min_confidence=0.6,
            regime_filter=regime.regime_name
        )
        
        # Formatear patrones
        patterns_text = "\n".join([
            f"- {p.get('description', 'N/A')} (confianza: {p.get('confidence', 0)})"
            for p in patterns[:10]  # Limitar a 10 patrones más relevantes
        ])
        
        # Formatear activos
        assets_text = "\n".join([
            f"- {a.get('symbol', 'N/A')}: {a.get('properties', {}).get('liquidity_score', 'N/A')}"
            for a in graph.assets[:5]  # Limitar a 5 activos
        ])
        
        # Formatear eventos recientes
        events_text = "\n".join([
            f"- {e.get('event_type', 'N/A')}: {e.get('impact_score', 0)} impacto"
            for e in graph.events[:5]  # Limitar a 5 eventos
        ])
        
        return f"""
        CONTEXTO DE MERCADO - RÉGIMEN: {regime.regime_name}
        
        PATRONES HISTÓRICOS RELEVANTES:
        {patterns_text}
        
        ACTIVOS BAJO ANÁLISIS:
        {assets_text}
        
        EVENTOS RECIENTES:
        {events_text}
        
        PRINCIPIOS DE RIESGO APLICABLES:
        - Kelly Criterion con cap según liquidez
        - Stop-loss dinámico basado en ATR del régimen
        - Position sizing reducido en alta volatilidad
        - Diversificación obligatoria en régimen HIGH_VOL
        
        VOLATILIDAD ACTUAL: {regime.volatility_index}
        CONDICIÓN DE LIQUIDEZ: {regime.liquidity_condition}
        """
    
    def _build_financial_agent_configs(
        self,
        roles: List[str],
        regime: MarketState
    ) -> List[dict]:
        """Construye configuraciones de agentes basadas en roles y régimen."""
        agent_configs = []
        
        for role in roles:
            if role not in self.financial_personas:
                continue
                
            persona = self.financial_personas[role]
            
            # Ajustar configuración según régimen
            if regime.regime_name in ["CRISIS", "HIGH_VOL"]:
                # En crisis, dar más peso a risk_manager
                if role == "risk_manager":
                    weight = 1.5
                elif role == "quant_trader":
                    weight = 0.7  # Reducir agresividad
                else:
                    weight = 1.0
            else:
                weight = 1.0
            
            agent_configs.append({
                "name": persona.role,
                "traits": persona.traits,
                "focus": persona.focus,
                "specialty": persona.specialty,
                "weight": weight,
                "system_prompt": self._build_agent_system_prompt(persona, regime),
            })
        
        return agent_configs
    
    def _build_agent_system_prompt(self, persona: FinancialPersona, regime: MarketState) -> str:
        """Construye prompt de sistema personalizado para cada agente."""
        base_prompt = f"""
        Eres un {persona.role} experto con las siguientes características:
        - Rasgos: {', '.join(persona.traits)}
        - Enfoque principal: {persona.focus}
        - Especialidad: {persona.specialty or 'General'}
        - Tolerancia al riesgo: {persona.risk_tolerance}
        
        Régimen de mercado actual: {regime.regime_name}
        Volatilidad: {regime.volatility_index}
        Liquidez: {regime.liquidity_condition}
        
        Tu objetivo es analizar el escenario proporcionado desde tu perspectiva única
        y contribuir al debate multi-agente con insights basados en tu especialidad.
        """
        
        # Añadir instrucciones específicas por régimen
        if regime.regime_name == "CRISIS":
            base_prompt += """
            ⚠️ ALERTA DE CRISIS: Prioriza preservación de capital sobre ganancias.
            Enfócate en identificar riesgos de cola y escenarios de estrés extremo.
            """
        elif regime.regime_name == "HIGH_VOL":
            base_prompt += """
            ⚠️ ALTA VOLATILIDAD: Sé conservador en proyecciones de precio.
            Considera estrategias de hedging y reducción de posición.
            """
        elif regime.regime_name == "TRENDING_BULL":
            base_prompt += """
            📈 TENDENCIA ALCISTA: Identifica oportunidades de momentum,
            pero mantén conciencia de posibles reversiones.
            """
        
        return base_prompt
    
    async def _execute_mirofish_simulation(
        self,
        seed: str,
        agents: List[dict],
        prediction_query: str,
        god_view_variables: dict,
        max_rounds: int
    ) -> MiroFishReport:
        """Ejecuta la simulación en MiroFish y retorna reporte estructurado."""
        
        payload = {
            "seed_document": seed,
            "agents": agents,
            "prediction_query": prediction_query,
            "god_view": god_view_variables if self.config.god_view_enabled else None,
            "max_rounds": max_rounds,
            "output_format": "structured_json",
        }
        
        try:
            async with self._client.post("/api/v1/simulate", json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise RuntimeError(f"MiroFish API error: {response.status} - {error_text}")
                
                result = await response.json()
                
                return MiroFishReport(
                    summary=result.get("summary", ""),
                    hypotheses=result.get("hypotheses", []),
                    agent_interactions=result.get("agent_interactions", []),
                    consensus_score=result.get("consensus_score", 0.0),
                    dissenting_views=result.get("dissenting_views", []),
                    confidence_distribution=result.get("confidence_distribution", {}),
                    metadata=result.get("metadata", {}),
                )
                
        except Exception as e:
            raise RuntimeError(f"Error ejecutando simulación MiroFish: {e}")
    
    def _parse_report_to_hypotheses(
        self,
        report: MiroFishReport,
        graph_context: KGSubgraph
    ) -> List[SimulationHypothesis]:
        """Convierte reporte de MiroFish a lista de hipótesis estructuradas."""
        hypotheses = []
        
        for hyp_data in report.hypotheses:
            hypothesis = SimulationHypothesis(
                hypothesis=hyp_data.get("statement", ""),
                confidence=hyp_data.get("confidence", 0.5),
                source="mirofish",
                reasoning_trace=[
                    {
                        "step": "agent_debate",
                        "details": report.agent_interactions[:5],  # Primeras 5 interacciones
                    },
                    {
                        "step": "consensus_building",
                        "details": {"score": report.consensus_score},
                    },
                ],
                regime_context=report.metadata.get("regime", "UNKNOWN"),
                predicted_direction=hyp_data.get("direction", "neutral"),
                time_horizon_hours=hyp_data.get("time_horizon", 24),
                calibration_metadata={
                    "consensus_score": report.consensus_score,
                    "dissenting_views_count": len(report.dissenting_views),
                    "total_agents": len(report.agent_interactions),
                },
            )
            hypotheses.append(hypothesis)
        
        return hypotheses
    
    def get_simulation_capabilities(self) -> dict:
        """Retorna capacidades del motor de simulación."""
        return {
            "engine": "MiroFish",
            "version": "0.1.2",
            "max_agents": self.config.max_agents,
            "avg_latency_seconds": 180,
            "supported_regimes": ["TRENDING_BULL", "TRENDING_BEAR", "RANGING", "HIGH_VOL", "CRISIS"],
            "output_format": "structured_hypotheses",
            "license": "AGPL-3.0",
            "god_view_enabled": self.config.god_view_enabled,
            "financial_personas": list(self.financial_personas.keys()),
            "base_url": self.config.base_url,
        }
    
    def set_calibrator(self, calibrator):
        """Establece el calibrador de confianza para hipótesis."""
        self.calibrator = calibrator


# Factory function para facilitar creación
def create_mirofish_adapter(config_dict: dict) -> MiroFishAdapter:
    """Factory para crear MiroFishAdapter desde diccionario de configuración."""
    config = MiroFishConfig(**config_dict)
    return MiroFishAdapter(config=config)
