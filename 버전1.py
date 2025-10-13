import streamlit as st
import pandas as pd
import folium
import geopandas as gpd
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import plotly.graph_objects as go
import joblib
import numpy as np


# --- 1. 데이터 및 AI 모델 로드 ---
@st.cache_data
def load_data_and_model():
    """대시보드에 필요한 모든 데이터와 훈련된 AI 모델을 로드합니다."""
    try:
        apt_master_df = pd.read_csv("master_data_with_radius(3km).csv")
        hourly_congestion_df = pd.read_csv("all_traffic_data_for_simulation.csv")
        roads_gdf = gpd.read_file("seoul_roads_with_congestion.geojson")
        speed_model = joblib.load("speed_prediction_model.joblib")
    except FileNotFoundError as e:
        st.error(f"오류: '{e.filename}' 파일을 찾을 수 없습니다. 데이터 처리 및 모델 훈련 스크립트를 먼저 실행해주세요.")
        return None, None, None, None, None

    apt_master_df.dropna(subset=['address'], inplace=True)
    apt_master_df['gu'] = apt_master_df['address'].apply(
        lambda x: x.split()[1] if isinstance(x, str) and len(x.split()) > 1 else None)
    apt_master_df.dropna(subset=['gu'], inplace=True)
    unique_apts_df = apt_master_df.drop_duplicates(subset=['apt_name']).copy()

    return unique_apts_df, apt_master_df, hourly_congestion_df, roads_gdf, speed_model


def get_color_by_congestion(congestion):
    if pd.isna(congestion): return 'gray'
    if congestion < 0.3:
        return 'green'
    elif congestion < 0.6:
        return 'yellow'
    elif congestion < 1.0:
        return 'orange'
    else:
        return 'red'


def format_time_label(minutes_float):
    if pd.isna(minutes_float) or minutes_float < 0: return "N/A"
    minutes = int(minutes_float)
    seconds = int(round((minutes_float - minutes) * 60))
    return f"{minutes}분 {seconds:02d}초"


# 데이터 및 모델 로드
unique_apts, master_data, hourly_congestion_df, roads_data, model = load_data_and_model()

if unique_apts is None:
    st.stop()

gu_list = ["구를 선택하세요"] + sorted(unique_apts['gu'].unique())
gu_centers = unique_apts.groupby('gu')[['latitude', 'longitude']].mean()

# --- 2. 대시보드 구성 ---
st.set_page_config(layout="wide", page_title="재건축 교통영향 분석", page_icon="🚧")
st.title("🚧 서울시 아파트 재건축 의사결정 Helper")
if 'map_clicked_apt' in st.session_state:
    st.session_state.selected_apartment = st.session_state.map_clicked_apt
    st.session_state.simulation_results = None  # 시뮬레이션 결과 초기화
    del st.session_state['map_clicked_apt']  # 임시 상태 변수 삭제

# 세션 상태 초기화
if 'simulation_results' not in st.session_state: st.session_state.simulation_results = None
if 'selected_gu' not in st.session_state: st.session_state.selected_gu = "구를 선택하세요"
if 'selected_apartment' not in st.session_state: st.session_state.selected_apartment = "아파트를 선택하세요"

# --- 3. 사이드바 – 입력 ---
st.sidebar.header("분석 대상 선택")
selected_gu = st.sidebar.selectbox("1. 구를 선택하세요.", gu_list, key='selected_gu')

apartments_in_gu_list = ["아파트를 선택하세요"]
if selected_gu != "구를 선택하세요":
    apartments_in_gu_list.extend(sorted(unique_apts[unique_apts['gu'] == selected_gu]['apt_name'].unique()))

selected_apartment = st.sidebar.selectbox("2. 아파트를 선택하세요.", apartments_in_gu_list, key='selected_apartment')
if selected_apartment == "아파트를 선택하세요":
    selected_apartment = None

if selected_apartment:
    apt_info_sidebar = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]
    st.sidebar.divider()
    st.sidebar.header("재건축 시뮬레이션 입력")
    new_units = st.sidebar.number_input("재건축 세대수", min_value=int(apt_info_sidebar['total_households']),
                                        value=int(apt_info_sidebar['total_households'] * 1.5))

    with st.sidebar.expander("예상 사업 이익 계산 (선택)"):
        exist_avg_pyeong = st.number_input("기존 평균 평형(평)", 10.0, 60.0, 34.0, 0.5)
        new_avg_pyeong = st.number_input("재건축 평균 평형(평)", 10.0, 60.0, 34.0, 0.5)
        new_price_per_pyeong = st.number_input("재건축 분양가(만원/평)", 500.0, 15000.0, 7000.0, 50.0)

        # 기존 코드에서 이 부분을 찾아 교체해 주세요.
        # 기존 코드에서 이 부분을 찾아 교체해 주세요.
        if st.sidebar.button("🤖 AI로 종합 분석 실행", type="primary", use_container_width=True):
            with st.spinner('AI가 예상 통행 시간을 예측하고 있습니다...'):
                # --- ✨ 핵심 수정 부분 (제안해주신 '정석' 모델 적용) ---
                # 1. 시뮬레이션 설정값 정의
                VEHICLES_PER_UNIT = 0.8  # 세대당 보유 차량 가정
                # 2. 총 증가 차량 대수 계산
                current_units = apt_info_sidebar['total_households']
                increase_in_units = new_units - current_units
                total_increase_in_vehicles = increase_in_units * VEHICLES_PER_UNIT
                # 3. 분석에 필요한 원본 데이터(교통량, 수용능력) 가져오기
                apt_traffic_info_sim = master_data[master_data['apt_name'] == selected_apartment]
                surrounding_link_ids = apt_traffic_info_sim['LINK ID'].unique()
                # 중요: 이 데이터프레임에 'volume_0'...'volume_23' 및 'Final_Capacity'가 있어야 함
                sim_df_hourly = hourly_congestion_df[hourly_congestion_df['LINK ID'].isin(surrounding_link_ids)].copy()
                # 'volume' 컬럼 이름 리스트 생성
                volume_cols = [f'volume_{i}' for i in range(24)]
                # 4. 시간대별로 증가 교통량을 배분하고 새로운 혼잡도 계산
                prediction_input_list = []
                for _, row in sim_df_hourly.iterrows():
                    # 해당 도로의 시간대별 교통량 패턴 계산
                    total_daily_volume = row[volume_cols].sum()
                    if total_daily_volume == 0:  # 교통량이 없는 도로의 경우 스킵
                        continue
                    # 기존 교통량 패턴에 비례하여 증가 차량을 시간대별로 배분
                    hourly_traffic_ratio = row[volume_cols] / total_daily_volume
                    increase_volume_per_hour = total_increase_in_vehicles * hourly_traffic_ratio
                    for hour in range(24):
                        # 기존 혼잡도 및 새로운 혼잡도 계산
                        old_volume = row[f'volume_{hour}']
                        final_capacity = row['Final_Capacity']
                        cong = old_volume / final_capacity
                        new_volume = old_volume + increase_volume_per_hour[f'volume_{hour}']
                        after_cong = new_volume / final_capacity
                        prediction_input_list.append(
                            {'LINK ID': row['LINK ID'], 'hour': hour, 'congestion': cong,
                             'after_congestion': after_cong})
                # --- ✨ 수정 끝 ---

                df_predict = pd.DataFrame(prediction_input_list)
                df_predict['congestion'] = df_predict['congestion'].clip(lower=0)
                df_predict['after_congestion'] = df_predict['after_congestion'].clip(lower=0)
                df_predict['LINK ID'] = df_predict['LINK ID'].astype('category')

                # (이하 AI 예측 및 결과 생성 로직은 동일)
                df_predict['predicted_speed_before'] = model.predict(df_predict[['congestion', 'LINK ID', 'hour']])
                X_after_predict = pd.DataFrame(
                    {'congestion': df_predict['after_congestion'], 'LINK ID': df_predict['LINK ID'],
                     'hour': df_predict['hour']}
                )
                df_predict['predicted_speed_after'] = model.predict(X_after_predict)

                df_predict['predicted_speed_after'] = np.minimum(df_predict['predicted_speed_before'],
                                                                 df_predict['predicted_speed_after'])
                df_predict['predicted_speed_before'] = df_predict['predicted_speed_before'].clip(lower=5)
                df_predict['predicted_speed_after'] = df_predict['predicted_speed_after'].clip(lower=5)

                road_lengths = roads_data[['level5.5_link_id', 'k_length']].rename(
                    columns={'level5.5_link_id': 'LINK ID'})
                df_predict = pd.merge(df_predict, road_lengths, on='LINK ID')

                df_predict['time_before_min'] = (df_predict['k_length'] / df_predict['predicted_speed_before']) * 60
                df_predict['time_after_min'] = (df_predict['k_length'] / df_predict['predicted_speed_after']) * 60

                st.session_state.simulation_results = df_predict
            st.success("AI 분석 완료!")

# --- 4. 메인 화면 레이아웃 ---
col1, col2 = st.columns([3, 2])

# 2사분면: 지도
with col1:
    st.subheader("📍 지도 분석")
    if selected_apartment:
        apt_info = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]
        apt_center = [apt_info['latitude'], apt_info['longitude']]
        m = folium.Map(location=apt_center, zoom_start=15, tiles="CartoDB positron")

        apt_surrounding_links = master_data[master_data['apt_name'] == selected_apartment]
        surrounding_link_ids = apt_surrounding_links['LINK ID'].unique()
        surrounding_roads_gdf = roads_data[roads_data['level5.5_link_id'].isin(surrounding_link_ids)].copy()

        if not surrounding_roads_gdf.empty:
            folium.GeoJson(
                surrounding_roads_gdf,
                style_function=lambda feature: {
                    'color': get_color_by_congestion(feature['properties'].get('avg_congestion')), 'weight': 5,
                    'opacity': 0.8},
                tooltip=folium.GeoJsonTooltip(fields=['level5.5_link_id', 'road_name', 'avg_congestion'],
                                              aliases=['도로 ID:', '도로명:', '평균 혼잡도:'])
            ).add_to(m)

        folium.Marker(location=apt_center, tooltip=apt_info['apt_name'],
                      icon=folium.Icon(color='purple', icon='star')).add_to(m)
        st_folium(m, width="100%", height=400, key=f"map_display_{selected_apartment}")

    elif selected_gu != "구를 선택하세요":
        gu_center_coords = gu_centers.loc[selected_gu]
        m = folium.Map(location=[gu_center_coords['latitude'], gu_center_coords['longitude']], zoom_start=13,
                       tiles="CartoDB positron")
        marker_cluster = MarkerCluster().add_to(m)
        apartments_in_gu_map = unique_apts[unique_apts['gu'] == selected_gu]
        for idx, row in apartments_in_gu_map.iterrows():
            folium.Marker(location=[row['latitude'], row['longitude']], tooltip=row['apt_name'],
                          icon=folium.Icon(color='blue', icon='home')).add_to(marker_cluster)
        map_output = st_folium(m, width="100%", height=400, key="map_gu")
        if map_output and map_output.get("last_object_clicked_tooltip"):
            clicked_apt_name = map_output["last_object_clicked_tooltip"]
            if clicked_apt_name in apartments_in_gu_map['apt_name'].tolist():
                # 직접 값을 바꾸는 대신, 임시 상태를 설정하고 재실행
                st.session_state.map_clicked_apt = clicked_apt_name
                st.rerun()
    else:
        m = folium.Map(location=[37.5665, 126.9780], zoom_start=11, tiles="CartoDB positron")
        st_folium(m, width="100%", height=400, key="map_initial")

# 1사분면: 기본 정보
with col2:
    st.subheader("📝 기본 정보")
    if selected_apartment:
        apt_info_main = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]
        total_households = apt_info_main['total_households']
        st.info(f"**{apt_info_main['apt_name']}** ({apt_info_main['gu']})")
        st.write(f"**총 세대수:** {total_households} 세대")
        st.write(f"**준공년도:** {apt_info_main['build_year']}년")
        st.write(f"**주소:** {apt_info_main['address']}")
        st.divider()
        st.write("**평형 구성**")


        def format_household_info(prop, total):
            if pd.isna(prop) or total == 0: return "정보 없음"
            count = int((prop / 100) * total);
            return f"{prop}% ({count} 세대)"


        p1 = format_household_info(apt_info_main['prop_under_60'], total_households)
        p2 = format_household_info(apt_info_main['prop_60_to_85'], total_households)
        p3 = format_household_info(apt_info_main['prop_85_to_135'], total_households)
        p4 = format_household_info(apt_info_main['prop_over_135'], total_households)
        st.text(f"60㎡ 이하: {p1}\n60-85㎡: {p2}\n85-135㎡: {p3}\n135㎡ 초과: {p4}")
    else:
        st.info("좌측 사이드바에서 분석 대상을 선택하세요.")

st.divider()
col3, col4 = st.columns([3, 2])

# 3사분면: 교통 분석 결과
with col3:
    st.subheader("📊 교통 영향 분석 (AI 예측)")
    if st.session_state.simulation_results is not None:
        sim_df = st.session_state.simulation_results
        road_options = sim_df['LINK ID'].unique()
        selected_road_id = st.selectbox("분석할 도로 ID를 선택하세요:", road_options)
        if selected_road_id:
            road_data = sim_df[sim_df['LINK ID'] == selected_road_id]
            road_length = road_data['k_length'].iloc[0]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=road_data['hour'], y=road_data['time_before_min'], mode='lines', name='개발 전'))
            fig.add_trace(go.Scatter(x=road_data['hour'], y=road_data['time_after_min'], mode='lines', name='개발 후',
                                     line=dict(dash='dash')))
            fig.update_layout(template="plotly_white", title=f"도로 ID: {selected_road_id} (길이: {road_length:.2f}km)",
                              xaxis_title="시간 (0시 - 23시)", yaxis_title="도로 통과 소요 시간 (분)", legend_title="시점")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("사이드바에서 'AI로 종합 분석 실행' 버튼을 눌러주세요.")

# 4사분면: 사업성 분석 결과
with col4:
    st.subheader("📑 사업 타당성 종합 분석")
    if st.session_state.simulation_results is not None and selected_apartment:
        sim_df = st.session_state.simulation_results
        apt_info_res = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]

        current_total_value = apt_info_res['total_households'] * exist_avg_pyeong * 5000
        new_total_value = new_units * new_avg_pyeong * new_price_per_pyeong
        expected_profit = new_total_value - current_total_value
        st.metric("예상 사업 이익 (단순 추정)", f"{expected_profit / 10000:,.1f} 억원",
                  f"{(expected_profit / current_total_value * 100 if current_total_value > 0 else 0):.1f}%")
        st.caption("※ 건축비 등 비용 미반영")
        st.divider()

        rush_hour_df = sim_df[sim_df['hour'].isin([7, 8, 9])]
        warnings = rush_hour_df[(rush_hour_df['time_after_min'] - rush_hour_df['time_before_min']) > 2]
        warning_roads = warnings['LINK ID'].unique()
        increase_ratio = new_units / apt_info_res['total_households'] if apt_info_res['total_households'] > 0 else 0
        potential_score = min(100, (increase_ratio - 1) * 100)

        c1, c2 = st.columns(2)
        c1.metric(label="💰 사업성 잠재력 점수", value=f"{potential_score:.1f} 점")
        c2.metric(label="⚠️ 출근길 정체 심화 도로 수", value=f"{len(warning_roads)} 개", delta_color="inverse")

        st.markdown("**📝 종합 의견**")
        opinion = ""
        if len(warning_roads) > 0:
            worst_road_id = int(warnings.groupby('LINK ID').apply(
                lambda x: (x['time_after_min'] - x['time_before_min']).mean()).idxmax())
            opinion += f"출근 시간대 **{worst_road_id}** 등 주요 도로의 통과 시간 증가로 교통 체증 심화가 우려됩니다. "
        else:
            opinion += "재건축으로 인한 출근 시간대 교통 영향은 크지 않을 것으로 예상됩니다. "
        if potential_score > 70:
            opinion += "세대수 증가폭이 커 **사업 잠재력이 매우 높은 단지**입니다."
        else:
            opinion += "사업 잠재력은 양호한 수준입니다."
        st.success(opinion)
    else:
        st.info("사이드바에서 'AI로 종합 분석 실행' 버튼을 눌러주세요.")