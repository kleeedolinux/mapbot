// Every text the index needs: zero-shot prompts (map / not map, good / bad) and PT-BR search suggestions.
// All are embedded with the retrieval query prefix, the same one the site uses for free-text search.
export const QUERY_PREFIX = "task: search result | query: ";

export const PROMPTS = {
  map: [
    "a map", "a world map with countries coloured by a statistic", "a choropleth map", "a map of a country with its regions",
    "a historical map", "um mapa", "um mapa do Brasil com os estados coloridos", "a map of Europe", "an infographic map with a legend",
    "a city map or transit map", "a topographic or satellite map",
  ],
  notmap: [
    "a photo of people", "a selfie", "a landscape photograph", "a meme", "a bar chart or line chart without any map",
    "a screenshot of text", "an advertisement or promotional banner", "a logo", "a portrait of a person", "a table of numbers",
    "a photo of a building or a street", "a quote written on a plain background", "a ranking list infographic with flags but no map",
  ],
  // good vs bad is about the THEME of the map: "ruim" = tosco (LARP, fantasy empires, alternate history, jokes, made-up stuff),
  // "bom" = a serious, informative map about something real.
  good: [
    "a serious, informative map based on real data, with a cited source",
    "a real statistical map comparing actual countries or states",
    "a real geographic map of actual places: relief, rivers, climate, cities",
    "a real historical map of borders and events that actually happened",
    "an educational reference map, factual and neutral",
    "um mapa sério e informativo, com dados reais e fonte",
    "um mapa com estatísticas reais por país ou por estado",
  ],
  bad: [
    "a LARP map: a nationalist fantasy of a greater country annexing its neighbours",
    "an alternate history map of an imaginary empire or a country that never existed",
    "a what-if scenario map with invented borders or a made-up future",
    "a meme map or shitpost map made as a joke",
    "a cringe map with a silly, pointless or ridiculous subject",
    "a map based on stereotypes, opinions or prejudice instead of data",
    "um mapa tosco: LARP, império imaginário, história alternativa ou zoeira",
    "um mapa de tema ridículo ou inventado, sem nenhum dado real",
  ],
};

const P = (s) => s.split("|").map((x) => x.trim()).filter(Boolean);

// name:preposition+name
const PLACES = P(`mundo:do mundo|Brasil:do Brasil|Europa:da Europa|América do Sul:da América do Sul|América Latina:da América Latina|América do Norte:da América do Norte|
África:da África|Ásia:da Ásia|Oceania:da Oceania|Oriente Médio:do Oriente Médio|Estados Unidos:dos Estados Unidos|China:da China|Rússia:da Rússia|Índia:da Índia|
Japão:do Japão|Alemanha:da Alemanha|França:da França|Itália:da Itália|Espanha:da Espanha|Portugal:de Portugal|Reino Unido:do Reino Unido|Argentina:da Argentina|
México:do México|Canadá:do Canadá|Austrália:da Austrália|Turquia:da Turquia|Ucrânia:da Ucrânia|Polônia:da Polônia|Bálcãs:dos Bálcãs|Escandinávia:da Escandinávia|
Amazônia:da Amazônia|Nordeste:do Nordeste|São Paulo:de São Paulo|Rio de Janeiro:do Rio de Janeiro|Minas Gerais:de Minas Gerais|Bahia:da Bahia|Rio Grande do Sul:do Rio Grande do Sul|
Paraná:do Paraná|Pernambuco:de Pernambuco|Ceará:do Ceará|Santa Catarina:de Santa Catarina|Goiás:de Goiás|Pará:do Pará|Amazonas:do Amazonas|Mediterrâneo:do Mediterrâneo|
Império Romano:do Império Romano|União Soviética:da União Soviética|Antártida:da Antártida|Caribe:do Caribe|Sudeste Asiático:do Sudeste Asiático|Colômbia:da Colômbia|Chile:do Chile|
Egito:do Egito|Irã:do Irã|Israel:de Israel|Coreia:da Coreia|Indonésia:da Indonésia|Nigéria:da Nigéria|África do Sul:da África do Sul|Grécia:da Grécia|Países Baixos:dos Países Baixos|Suíça:da Suíça|Irlanda:da Irlanda`)
  .map((s) => s.split(":"));

const THEMES = P(`população|densidade demográfica|PIB|PIB per capita|renda|salário mínimo|desemprego|pobreza|desigualdade|IDH|expectativa de vida|natalidade|
idiomas|línguas|religião|etnias|imigração|migração|educação|alfabetização|universidades|saúde|obesidade|consumo de álcool|café|cerveja|vinho|
clima|temperatura|chuva|relevo|rios|florestas|desmatamento|biomas|vegetação|agricultura|soja|pecuária|energia|energia solar|energia nuclear|petróleo|mineração|
futebol|Copa do Mundo|times de futebol|olimpíadas|eleições|política|democracia|corrupção|criminalidade|homicídios|violência|exércitos|guerras|conflitos|
fronteiras|capitais|bandeiras|fusos horários|rodovias|ferrovias|trens de alta velocidade|metrô|aeroportos|portos|turismo|internet|preço da gasolina|
custo de vida|impostos|inflação|dívida pública|comércio exterior|exportações|importações|moedas|felicidade|nomes mais comuns|sobrenomes|comidas típicas|
impérios|colonização|história|Segunda Guerra Mundial|Idade Média|descobrimentos|povos indígenas|escravidão|independência|terremotos|vulcões|ilhas|desertos|
montanhas|oceanos|nível do mar|poluição|emissões de CO2|mudanças climáticas|animais|vacinação|envelhecimento|urbanização|cidades mais populosas|área dos países|
países mais ricos|países mais pobres|estados brasileiros|regiões do Brasil|municípios|sotaques|tecnologia|redes sociais|carros elétricos|casamento|divórcio|suicídio|tabagismo`);

const STYLES = P(`mapa político|mapa físico|mapa histórico|mapa antigo|mapa-múndi|mapa temático|mapa coroplético|mapa de calor|mapa topográfico|mapa de satélite|
mapa engraçado|mapa curioso|mapa comparativo|mapa de metrô|mapa em 3D|mapa minimalista|mapa colorido|mapa com legenda|mapa de rotas|mapa de fronteiras|
mapas bonitos|mapas detalhados|mapas estranhos|comparação de tamanho entre países|projeções cartográficas|mapa mudo|mapa de bandeiras|mapa noturno|mapa de densidade|infográfico com mapa`);

export function suggestions() {
  const out = new Set();
  for (const [, de] of PLACES) out.add(`mapa ${de}`);
  for (const t of THEMES) {
    out.add(`mapa de ${t}`);
    out.add(`${t} por país`);
    out.add(`${t} no mundo`);
    out.add(`${t} no Brasil`);
    out.add(`${t} na Europa`);
    out.add(`${t} por estado`);
  }
  for (const s of STYLES) out.add(s);
  for (const s of STYLES.slice(0, 6)) for (const [, de] of PLACES.slice(0, 12)) out.add(`${s} ${de}`);
  for (const t of THEMES.slice(0, 40)) for (const [, de] of PLACES.slice(2, 12)) out.add(`${t} ${de}`);
  return [...out];
}

export function allTexts() {
  return [...new Set([...Object.values(PROMPTS).flat(), ...suggestions()])];
}
