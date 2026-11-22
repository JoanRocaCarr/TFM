# Decisions metodològiques i limitacions

Aquest document separa les decisions implementades de les qüestions que encara necessiten validació acadèmica.

## Decisions implementades

1. **Unitat d'anàlisi:** país-setmana ISO; les fonts diàries o setmanals de l'OMS s'agreguen per setmana ISO.
2. **Setmanes absents:** s'introdueixen a l'eix temporal però les variables reportades romanen absents. No s'imputen zeros.
3. **Revisions de la font:** es conserven els valors negatius de correcció i es comptabilitzen a l'informe de qualitat.
4. **Integració WDI:** unió per codi ISO3 i any, amb retard conservador d'un any per defecte (`release_lag_years`). No es fa interpolació temporal automàtica dels indicadors anuals.
5. **Clima:** entrada CSV normalitzada i opcional. El proveïdor, la llicència i la granularitat s'han de definir abans de l'experiment final.
6. **Objectiu:** mortalitat reportada acumulada a les quatre setmanes posteriors, per 100.000 habitants. És un proxy provisional.
7. **Predictors:** imputació dins del pipeline i ajustada només amb les dades d'entrenament. Les variables de recompte contemporani i acumulat no s'inclouen com a predictors; sí que es permeten retards i mitjanes retrospectives.
8. **Validació temporal:** folds sobre setmanes úniques, no sobre l'ordre de les files país-setmana. S'aplica una bretxa de quatre setmanes per reduir el solapament entre les etiquetes futures de train i validació.
9. **Validació geogràfica:** LORO, deixant fora una regió OMS cada vegada. Només s'han d'informar les regions efectivament presents a les dades.
10. **Deep learning:** seqüències de longitud configurable dins de cada país; s'eliminen finestres que travessen setmanes no consecutives. Imputació/escalat ajustats amb train i early stopping temporal.
11. **Transfer learning:** arquitectura i predictors han de coincidir exactament; si no, el codi bloqueja la transferència. Es comparen entrenament des de zero, encoder congelat i fine-tuning complet.
12. **Interpretabilitat:** Tree SHAP per models d'arbres i Gradient SHAP per models profunds. Per als models seqüencials, les contribucions s'agreguen al llarg del temps sumant-les per predictor.

## Decisions pendents de validació

- La definició de gravetat: mortalitat reportada, hospitalització, UCI, letalitat o un indicador compost.
- La idoneïtat de COVID-19 com a domini font per transferir coneixement a altres malalties.
- El proveïdor climàtic, les variables, la resolució i el tractament de dades meteorològiques agregades a país.
- La comparabilitat entre les definicions de casos/morts per a COVID-19, grip A, grip espanyola i hantavirus.
- La interpretació epidemiològica d'una taxa de morts reportades i el biaix derivat de notificació, testatge i revisions retrospectivament.
- Els anys definitius d'entrenament/test i la cobertura mínima per país/regió.
- La necessitat de bootstrap per blocs temporals o països en els intervals d'incertesa finals.

## No fer

- No presentar els resultats de COVID-19 com a validació d'una malaltia diferent.
- No completar valors absents amb zero sense evidència que la no-notificació signifiqui absència d'esdeveniments.
- No interpretar els indicadors WDI anuals com a dades setmanals.
- No reportar valors, comparacions, llindars SHAP o guanys de transfer learning fins a executar i revisar els experiments amb dades reals.
