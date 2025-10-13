import streamlit as st
import pandas as pd
import folium
import geopandas as gpd
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import plotly.graph_objects as go
import joblib
import numpy as np
from shapely.geometry import Point


# --- 1. 데이터 및 AI 모델 로드 ---
@st.cache_data
def load_data_and_model():
    """
    대시보드에 필요한 모든 데이터를 로드합니다.
    """
    try:
        apt_master_df = pd.read_csv("temp/master_data_with_radius(3km).csv", dtype={'LINK ID': str})
        hourly_congestion_df = pd.read_csv("temp/all_traffic_data_for_simulation.csv", dtype={'LINK ID': str})
        roads_gdf = gpd.read_file("temp/seoul_roads_with_congestion.geojson")
        roads_gdf['level5.5_link_id'] = roads_gdf['level5.5_link_id'].astype(str)
        speed_model = joblib.load("temp/speed_prediction_model.joblib")
        price_df = pd.read_csv("outside_data/gu_average_price.csv")

    except FileNotFoundError as e:
        st.error(f"오류: '{e.filename}' 파일을 찾을 수 없습니다. 모든 필수 파일이 app.py와 같은 폴더에 있는지 확인해주세요.")
        return None, None, None, None, None, None

    price_df.rename(columns={'지역구': 'gu', '평균_평단가': 'price_per_pyeong'}, inplace=True)

    apt_master_df.dropna(subset=['address'], inplace=True)
    apt_master_df['gu'] = apt_master_df['address'].apply(
        lambda x: x.split()[1] if isinstance(x, str) and len(x.split()) > 1 else None)
    apt_master_df.dropna(subset=['gu'], inplace=True)
    unique_apts_df = apt_master_df.drop_duplicates(subset=['apt_name']).copy()

    return unique_apts_df, apt_master_df, hourly_congestion_df, roads_gdf, speed_model, price_df


# --- 2. 보조 함수 정의 ---
def find_nearest_road(roads_gdf, lat, lng):
    """주어진 위경도 클릭 지점에서 가장 가까운 도로의 LINK ID를 반환합니다."""
    if roads_gdf is None or roads_gdf.empty: return None
    try:
        clicked_point = Point(lng, lat)
        distances = roads_gdf.geometry.distance(clicked_point)
        return str(roads_gdf.loc[distances.idxmin()]['level5.5_link_id'])
    except Exception:
        return None


def get_color_by_congestion(congestion):
    """혼잡도 값에 따라 도로 색상을 반환합니다."""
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
    """소수점 형태의 분(minute)을 'X분 Y초' 문자열로 변환합니다."""
    if pd.isna(minutes_float) or minutes_float < 0: return "N/A"
    minutes = int(minutes_float)
    seconds = int(round((minutes_float - minutes) * 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}분 {seconds:02d}초"


def get_price_from_data(price_df, gu):
    """'구' 이름을 받아 해당하는 평당가를 반환합니다."""
    filtered_price = price_df[price_df['gu'] == gu]
    if not filtered_price.empty:
        return filtered_price['price_per_pyeong'].iloc[0] / 10000
    else:
        return price_df['price_per_pyeong'].mean() / 10000


def reset_selection_states():
    """'구'나 '아파트'가 변경될 때 호출되어 분석 상태를 깨끗이 초기화합니다."""
    st.session_state.simulation_results = None
    st.session_state.highlighted_road = None
    st.session_state.financial_results = None


# --- 3. 초기 설정 및 데이터 로드 ---
unique_apts, master_data, hourly_congestion_df, roads_data, model, price_df = load_data_and_model()

if unique_apts is None:
    st.stop()

gu_list = ["구를 선택하세요"] + sorted(unique_apts['gu'].unique())
gu_centers = unique_apts.groupby('gu')[['latitude', 'longitude']].mean()

st.set_page_config(layout="wide", page_title="재건축 교통영향 분석", page_icon="🚧")
st.title("🚧 서울시 아파트 재건축 의사결정 Helper")

if 'simulation_results' not in st.session_state: st.session_state.simulation_results = None
if 'financial_results' not in st.session_state: st.session_state.financial_results = None
if 'highlighted_road' not in st.session_state: st.session_state.highlighted_road = None
if 'map_clicked_apt' in st.session_state:
    st.session_state.selected_apartment = st.session_state.map_clicked_apt
    reset_selection_states()
    del st.session_state['map_clicked_apt']

# --- 4. 사이드바 – 입력 ---
st.sidebar.header("분석 대상 선택")
selected_gu = st.sidebar.selectbox("1. 구를 선택하세요.", gu_list, key='selected_gu', on_change=reset_selection_states)

apartments_in_gu_list = ["아파트를 선택하세요"]
if selected_gu != "구를 선택하세요":
    apartments_in_gu_list.extend(sorted(unique_apts[unique_apts['gu'] == selected_gu]['apt_name'].unique()))

selected_apartment = st.sidebar.selectbox("2. 아파트를 선택하세요.", apartments_in_gu_list, key='selected_apartment',
                                          on_change=reset_selection_states)
if selected_apartment == "아파트를 선택하세요": selected_apartment = None

if selected_apartment:
    apt_info_sidebar = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]
    st.sidebar.divider()
    st.sidebar.header("📈 재건축 미래가치 시뮬레이션")

    st.markdown("##### **1. 사업 개요 설정**")
    new_units = st.sidebar.number_input("총 신축 세대수", min_value=int(apt_info_sidebar['total_households']),
                                        value=int(apt_info_sidebar['total_households'] * 1.5))
    exist_avg_pyeong = st.sidebar.number_input("조합원 평균 평형(평)", 10.0, 80.0, 34.0, 0.5, help="조합원 분양 면적의 기준이 됩니다.")
    new_avg_pyeong = st.sidebar.number_input("일반분양 평균 평형(평)", 10.0, 80.0, 34.0, 0.5, help="일반 분양 면적의 기준이 됩니다.")
    project_duration_years = st.sidebar.slider("예상 사업 기간 (년)", 3, 10, 5, help="사업 기간 동안의 집값 상승을 반영합니다.")

    st.markdown("##### **2. 비용 및 분양가 설정**")
    CONSTRUCTION_COST_PER_PYEONG = 750  # 단위: 만원
    st.sidebar.metric("평당 건축비 (고정)", f"{CONSTRUCTION_COST_PER_PYEONG:,.0f} 만원")
    other_costs_percentage = st.sidebar.slider("기타 사업비 비율 (%)", 5.0, 25.0, 15.0, 1.0,
                                               help="총 분양수익 대비 금융, 인허가, 마케팅 비용 등의 비율입니다.")

    annual_appreciation_rate = st.sidebar.slider("연평균 집값 상승률 (%)", 1.0, 10.0, 3.5, 0.5,
                                                 help="미래 시점의 일반 분양가를 예측하는 데 사용됩니다.")
    current_price_per_pyeong = st.sidebar.number_input("현재 평당 시세 (만원)", min_value=100.0, value=float(
        get_price_from_data(price_df, apt_info_sidebar['gu'])), help="기존 주택 감정평가액 산정의 기준이 됩니다.")
    member_sale_price_per_pyeong = st.sidebar.number_input("조합원 평당 분양가 (만원)", min_value=100.0,
                                                           value=float(current_price_per_pyeong * 0.9),
                                                           help="조합원에게 공급되는 아파트의 평당 가격입니다.")

    if st.sidebar.button("🤖 AI로 종합 분석 실행", type="primary", use_container_width=True):
        st.session_state.highlighted_road = None
        st.session_state.sim_params = {
            "new_units": new_units,
            "exist_avg_pyeong": exist_avg_pyeong,
            "new_avg_pyeong": new_avg_pyeong,
            "project_duration_years": project_duration_years,
            "annual_appreciation_rate": annual_appreciation_rate,
            "other_costs_percentage": other_costs_percentage,
            "construction_cost_per_pyeong": CONSTRUCTION_COST_PER_PYEONG,
            "current_price_per_pyeong": current_price_per_pyeong,
            "member_sale_price_per_pyeong": member_sale_price_per_pyeong
        }

        with st.spinner('AI가 미래가치 및 교통 영향을 예측합니다...'):
            # --- 교통 영향 시뮬레이션 ---
            VEHICLES_PER_UNIT = 0.8
            increase_in_units = new_units - apt_info_sidebar['total_households']
            total_increase_in_vehicles = increase_in_units * VEHICLES_PER_UNIT
            surrounding_link_ids = master_data[master_data['apt_name'] == selected_apartment]['LINK ID'].unique()
            sim_df_hourly = hourly_congestion_df[hourly_congestion_df['LINK ID'].isin(surrounding_link_ids)].copy()
            apt_location = unique_apts[unique_apts['apt_name'] == selected_apartment][['latitude', 'longitude']].iloc[0]
            apartment_point = Point(apt_location['longitude'], apt_location['latitude'])
            surrounding_roads_gdf_sim = roads_data[roads_data['level5.5_link_id'].isin(surrounding_link_ids)].copy()
            surrounding_roads_gdf_sim['distance_from_apt'] = surrounding_roads_gdf_sim.geometry.distance(
                apartment_point)
            distance_df = surrounding_roads_gdf_sim[['level5.5_link_id', 'distance_from_apt']].rename(
                columns={'level5.5_link_id': 'LINK ID'})
            sim_df_hourly = pd.merge(sim_df_hourly, distance_df, on='LINK ID', how='left')
            sim_df_hourly['final_weight'] = 1 / (sim_df_hourly['distance_from_apt'] + 1e-5)
            total_weight_sum = sim_df_hourly['final_weight'].sum()
            sim_df_hourly['increase_in_vehicles_per_road'] = total_increase_in_vehicles * (
                        sim_df_hourly['final_weight'] / total_weight_sum) if total_weight_sum > 0 else 0
            prediction_input_list = []
            volume_cols = [f'volume_{i}' for i in range(24)]
            for _, row in sim_df_hourly.iterrows():
                total_daily_volume = row[volume_cols].sum()
                if total_daily_volume == 0: continue
                hourly_traffic_ratio = row[volume_cols] / total_daily_volume
                increase_volume_per_hour = row['increase_in_vehicles_per_road'] * hourly_traffic_ratio
                for hour in range(24):
                    old_volume, final_capacity = row[f'volume_{hour}'], row['Final_Capacity']
                    cong = old_volume / final_capacity
                    new_volume = old_volume + increase_volume_per_hour[f'volume_{hour}']
                    after_cong = new_volume / final_capacity
                    prediction_input_list.append(
                        {'LINK ID': row['LINK ID'], 'hour': hour, 'congestion': cong, 'after_congestion': after_cong})
            df_predict = pd.DataFrame(prediction_input_list)
            if not df_predict.empty:
                df_predict[['congestion', 'after_congestion']] = df_predict[['congestion', 'after_congestion']].clip(
                    lower=0, upper=2)
                df_predict['LINK ID'] = df_predict['LINK ID'].astype('category')
                df_predict['predicted_speed_before'] = model.predict(df_predict[['congestion', 'LINK ID', 'hour']])
                df_predict['predicted_speed_after'] = model.predict(pd.DataFrame(
                    {'congestion': df_predict['after_congestion'], 'LINK ID': df_predict['LINK ID'],
                     'hour': df_predict['hour']}))
                df_predict['predicted_speed_after'] = np.minimum(df_predict['predicted_speed_before'],
                                                                 df_predict['predicted_speed_after'])
                df_predict[['predicted_speed_before', 'predicted_speed_after']] = df_predict[
                    ['predicted_speed_before', 'predicted_speed_after']].clip(lower=5)
                road_lengths = roads_data[['level5.5_link_id', 'k_length']].rename(
                    columns={'level5.5_link_id': 'LINK ID'})
                df_predict = pd.merge(df_predict, road_lengths, on='LINK ID')
                df_predict['time_before_min'] = (df_predict['k_length'] / df_predict['predicted_speed_before']) * 60
                df_predict['time_after_base_min'] = (df_predict['k_length'] / df_predict['predicted_speed_after']) * 60
                df_predict['impact_factor'] = 1 + (df_predict['congestion'] ** 2)
                df_predict['time_after_min'] = df_predict['time_after_base_min'] * df_predict['impact_factor']
                st.session_state.simulation_results = df_predict
            else:
                st.error("시뮬레이션 데이터를 생성하는 데 실패했습니다.")

            # --- 재건축 사업성 상세 분석 로직 (건설사 관점) ---
            params = st.session_state.sim_params
            apt_info_res = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]

            # 1. 미래 일반 분양가 예측 (단위: 만원/평)
            future_general_price_per_pyeong = params['current_price_per_pyeong'] * (
                        1 + params['annual_appreciation_rate'] / 100) ** params['project_duration_years']

            # 2. 총 분양수익 (새 아파트 분양 총액) 계산 (단위: 억원)
            general_sale_units = params['new_units'] - apt_info_res['total_households']
            general_sale_revenue = general_sale_units * params[
                'new_avg_pyeong'] * future_general_price_per_pyeong if general_sale_units > 0 else 0
            member_sale_revenue = apt_info_res['total_households'] * params['exist_avg_pyeong'] * params[
                'member_sale_price_per_pyeong']
            total_revenue = (general_sale_revenue + member_sale_revenue) / 10000

            # 3. 총 사업비 계산 (단위: 억원)
            total_construction_cost_raw = params['new_units'] * params['new_avg_pyeong'] * params[
                'construction_cost_per_pyeong']
            total_construction_cost = total_construction_cost_raw / 10000
            other_costs = total_revenue * (params['other_costs_percentage'] / 100)
            total_project_cost = total_construction_cost + other_costs

            # 4. 건설사 관점의 사업 이익 계산
            project_profit_before_tax = total_revenue - total_project_cost
            profit_margin = (project_profit_before_tax / total_revenue) * 100 if total_revenue > 0 else 0

            # 5. 조합 사업성 분석 (비례율, 추가 분담금 등)
            # 종전자산 평가액 (기존 조합원 자산 총액)
            avg_appraisal_value = params['exist_avg_pyeong'] * params['current_price_per_pyeong']
            total_appraisal_value = (apt_info_res['total_households'] * avg_appraisal_value) / 10000  # 단위: 억원

            # 비례율(%) = ( (총 분양수익 - 총 사업비) / 종전자산 평가액 ) * 100
            proportionality_ratio = ((
                                                 total_revenue - total_project_cost) / total_appraisal_value) if total_appraisal_value > 0 else 1.0

            # 조합원 1인 기준 추가 분담금
            appraisal_value_per_member = avg_appraisal_value / 10000
            rights_value_per_member = appraisal_value_per_member * proportionality_ratio
            member_sale_price_total = (params['exist_avg_pyeong'] * params['member_sale_price_per_pyeong']) / 10000
            additional_burden_per_member = member_sale_price_total - rights_value_per_member

            # 분석 결과를 세션 상태에 저장
            st.session_state.financial_results = {
                # 건설사 관점
                "project_profit_before_tax": project_profit_before_tax,
                "profit_margin_pct": profit_margin,
                "total_revenue": total_revenue,
                "total_construction_cost": total_construction_cost,
                "other_costs": other_costs,
                # 조합 관점 (리스크 관리용)
                "proportionality_ratio_pct": proportionality_ratio * 100,
                "additional_burden_per_member": additional_burden_per_member,
            }
            st.success("AI 분석 완료!")

# --- 5. 메인 화면 레이아웃 ---
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📍 지도 분석")
    map_title_suffix = "(현재 상태)"
    if selected_apartment:
        apt_info = unique_apts[unique_apts['apt_name'] == selected_apartment].iloc[0]
        apt_center = [apt_info['latitude'], apt_info['longitude']]
        m = folium.Map(location=apt_center, zoom_start=15, tiles="CartoDB positron")
        surrounding_link_ids = master_data[master_data['apt_name'] == selected_apartment]['LINK ID'].unique()
        surrounding_roads_gdf = roads_data[roads_data['level5.5_link_id'].isin(surrounding_link_ids)].copy()
        if st.session_state.simulation_results is not None:
            map_title_suffix = "<span style='color:red;'>(개발 후 예측)</span>"
            sim_df_map = st.session_state.simulation_results
            avg_after_congestion = sim_df_map.groupby('LINK ID')['after_congestion'].mean().reset_index()
            surrounding_roads_gdf = pd.merge(surrounding_roads_gdf, avg_after_congestion, left_on='level5.5_link_id',
                                             right_on='LINK ID', how='left')
            folium.GeoJson(surrounding_roads_gdf, style_function=lambda f: {
                'color': get_color_by_congestion(f['properties'].get('after_congestion')), 'weight': 6, 'opacity': 0.9},
                           tooltip=folium.GeoJsonTooltip(fields=['level5.5_link_id', 'road_name', 'after_congestion'],
                                                         aliases=['도로 ID:', '도로명:', '개발 후 혼잡도:'])).add_to(m)
        else:
            if not surrounding_roads_gdf.empty:
                folium.GeoJson(surrounding_roads_gdf, style_function=lambda f: {
                    'color': get_color_by_congestion(f['properties'].get('avg_congestion')), 'weight': 5,
                    'opacity': 0.8},
                               tooltip=folium.GeoJsonTooltip(fields=['level5.5_link_id', 'road_name', 'avg_congestion'],
                                                             aliases=['도로 ID:', '도로명:', '현재 혼잡도:'])).add_to(m)
        if st.session_state.get('highlighted_road'):
            highlight_id = st.session_state.highlighted_road
            highlight_road_gdf = surrounding_roads_gdf[surrounding_roads_gdf['level5.5_link_id'] == highlight_id]
            if not highlight_road_gdf.empty:
                folium.GeoJson(highlight_road_gdf,
                               style_function=lambda x: {'color': '#FF00FF', 'weight': 10, 'opacity': 1},
                               tooltip=f"선택된 도로: {highlight_id}").add_to(m)
        folium.Marker(location=apt_center, tooltip=apt_info['apt_name'],
                      icon=folium.Icon(color='purple', icon='star')).add_to(m)
        st.markdown(f"**{selected_apartment} 주변 도로 {map_title_suffix}**", unsafe_allow_html=True)
        map_output = st_folium(m, width="100%", height=400, key=f"map_display_{selected_apartment}")
        if map_output and map_output.get("last_clicked"):
            lat, lng = map_output["last_clicked"]["lat"], map_output["last_clicked"]["lng"]
            nearest_road_id = find_nearest_road(surrounding_roads_gdf, lat, lng)
            if nearest_road_id and st.session_state.highlighted_road != nearest_road_id:
                st.session_state.highlighted_road = nearest_road_id
                st.toast(f"도로 ID: {nearest_road_id} 선택됨")
                st.rerun()
    elif selected_gu != "구를 선택하세요":
        gu_center_coords = gu_centers.loc[selected_gu]
        m = folium.Map(location=[gu_center_coords['latitude'], gu_center_coords['longitude']], zoom_start=13,
                       tiles="CartoDB positron")
        marker_cluster = MarkerCluster().add_to(m)
        apartments_in_gu_map = unique_apts[unique_apts['gu'] == selected_gu]
        for idx, row in apartments_in_gu_map.iterrows():
            folium.Marker(location=[row['latitude'], row['longitude']], tooltip=row['apt_name'],
                          icon=folium.Icon(color='blue', icon='home')).add_to(marker_cluster)
        st.markdown("**지도에서 분석할 아파트를 클릭하세요.**")
        map_output = st_folium(m, width="100%", height=400, key="map_gu")
        if map_output and map_output.get("last_object_clicked_tooltip"):
            clicked_apt_name = map_output["last_object_clicked_tooltip"]
            if clicked_apt_name in apartments_in_gu_map['apt_name'].tolist():
                st.session_state.map_clicked_apt = clicked_apt_name
                st.rerun()
    else:
        m = folium.Map(location=[37.5665, 126.9780], zoom_start=11, tiles="CartoDB positron")
        st.markdown("**좌측 사이드바에서 분석할 '구'를 선택하세요.**")
        st_folium(m, width="100%", height=400, key="map_initial")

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
        p1 = f"{apt_info_main['prop_under_60']}% ({int((apt_info_main['prop_under_60'] / 100) * total_households)} 세대)"
        p2 = f"{apt_info_main['prop_60_to_85']}% ({int((apt_info_main['prop_60_to_85'] / 100) * total_households)} 세대)"
        p3 = f"{apt_info_main['prop_85_to_135']}% ({int((apt_info_main['prop_85_to_135'] / 100) * total_households)} 세대)"
        p4 = f"{apt_info_main['prop_over_135']}% ({int((apt_info_main['prop_over_135'] / 100) * total_households)} 세대)"
        st.text(f"60㎡ 이하: {p1}\n60-85㎡: {p2}\n85-135㎡: {p3}\n135㎡ 초과: {p4}")
    else:
        st.info("좌측 사이드바에서 분석 대상을 선택하세요.")

st.divider()
col3, col4 = st.columns([3, 2])

with col3:
    st.subheader("📊 교통 영향 분석 (AI 예측)")
    if st.session_state.simulation_results is not None:
        if st.session_state.highlighted_road:
            selected_road_id = st.session_state.highlighted_road
            road_data = st.session_state.simulation_results[
                st.session_state.simulation_results['LINK ID'] == selected_road_id].copy()
            if road_data.empty:
                st.warning(f"선택된 도로(ID: {selected_road_id})에 대한 분석 데이터가 없습니다.")
            else:
                try:
                    road_length = road_data['k_length'].iloc[0]
                    road_data['time_before_text'] = road_data['time_before_min'].apply(format_time_label)
                    road_data['time_after_text'] = road_data['time_after_min'].apply(format_time_label)
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(x=road_data['hour'], y=road_data['time_before_min'], mode='lines', name='개발 전',
                                   customdata=road_data['time_before_text'],
                                   hovertemplate='<b>%{customdata}</b><extra></extra>'))
                    fig.add_trace(
                        go.Scatter(x=road_data['hour'], y=road_data['time_after_min'], mode='lines', name='개발 후',
                                   line=dict(dash='dash'), customdata=road_data['time_after_text'],
                                   hovertemplate='<b>%{customdata}</b><extra></extra>'))
                    valid_data = pd.concat([road_data['time_before_min'], road_data['time_after_min']]).replace(
                        [np.inf, -np.inf], np.nan).dropna()
                    if not valid_data.empty:
                        y_min, y_max = valid_data.min(), valid_data.max()
                        padding = (y_max - y_min) * 0.1
                        y_range_min = max(0, y_min - padding)
                        y_range_max = y_max + padding
                        y_start = np.floor(y_range_min * 2) / 2
                    else:
                        y_start, y_range_max = 0, 5
                    tick_step = 0.5
                    tick_vals = np.arange(y_start, y_range_max + tick_step, tick_step)
                    tick_texts = [format_time_label(val) for val in tick_vals]
                    fig.update_layout(template="plotly_white",
                                      title=f"<b>도로 ID: {selected_road_id}</b> (길이: {road_length:.2f}km)",
                                      xaxis_title="시간 (0시 - 23시)", yaxis_title="도로 통과 소요 시간", legend_title="시점",
                                      yaxis=dict(tickvals=tick_vals, ticktext=tick_texts,
                                                 range=[tick_vals[0], tick_vals[-1]]))
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"그래프를 표시하는 중 오류가 발생했습니다: {e}")
        else:
            st.info("↑ 지도에서 분석할 도로를 직접 클릭하세요.")
    else:
        st.info("사이드바에서 'AI로 종합 분석 실행' 버튼을 눌러주세요.")

# --- 4사분면: 📋 전문가용 분석 대시보드 (건설사 관점) ---
with col4:
    st.subheader("📋 종합 사업 타당성 분석")

    if st.session_state.get('financial_results') is not None:
        # --- 1. 데이터 준비 ---
        results = st.session_state.financial_results

        # --- 2. 대시보드 시각화 (건설사 관점) ---
        st.markdown("##### **Executive Summary (Project-level)**")
        kpi1, kpi2, kpi3 = st.columns(3)

        # KPI 1: 예상 사업 이익 (세전)
        kpi1.metric("💰 예상 사업 이익 (세전)", f"{results['project_profit_before_tax']:,.1f} 억원")

        # KPI 2: 예상 이익률
        kpi2.metric("📈 예상 이익률", f"{results['profit_margin_pct']:.1f}%")

        # KPI 3: 추정 비례율 (Go/No-Go 판단 지표)
        proportionality_delta = results['proportionality_ratio_pct'] - 100
        kpi3.metric("🔑 조합 사업성 (비례율)", f"{results['proportionality_ratio_pct']:.1f}%",
                    f"{proportionality_delta:.1f}% vs 기준 100%",
                    help="비례율은 조합의 수익성을 나타내며, 100% 이상이어야 조합원 동의 확보가 용이합니다. 사업 추진의 핵심 리스크 지표입니다.")

        st.write("---")

        # 재무 폭포 차트 (건설사 관점)
        st.markdown("##### **프로젝트 재무 전망 (Financial Outlook)**")
        fig_waterfall = go.Figure(go.Waterfall(
            name="재무 흐름", orientation="v",
            measure=["relative", "relative", "relative", "total"],
            x=["총 분양 매출", "총 공사비", "기타 사업비", "세전 사업 이익"],
            text=[f"{val:,.1f}" for val in
                  [results['total_revenue'], -results['total_construction_cost'], -results['other_costs'],
                   results['project_profit_before_tax']]],
            y=[results['total_revenue'], -results['total_construction_cost'], -results['other_costs'], 0],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        fig_waterfall.update_layout(title="사업 수익-비용 구조 (단위: 억원)", showlegend=False, height=350,
                                    margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig_waterfall, use_container_width=True)

        st.write("---")

        # 조합 사업성 및 교통 리스크 분석
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            st.markdown("##### **주요 성공 요인**")
            st.info(f"**조합원 평균 분담금:** `{results['additional_burden_per_member']:,.2f}` 억원")
            if results['additional_burden_per_member'] < 0:
                st.write("▷ 조합원에게 환급금이 발생하여, 사업 동의 확보가 매우 긍정적일 것으로 예상됩니다.")
            else:
                st.write("▷ 추가 분담금 수준이 조합원의 수용 가능 범위 내에 있는지 면밀한 검토가 필요합니다.")

        with sub_col2:
            st.markdown("##### **대외 리스크**")
            sim_df = st.session_state.simulation_results
            rush_hour_df = sim_df[sim_df['hour'].isin([7, 8, 9])].copy()
            rush_hour_df['delay_min'] = rush_hour_df['time_after_min'] - rush_hour_df['time_before_min']
            warnings_count = len(rush_hour_df[rush_hour_df['delay_min'] > 1.0].drop_duplicates('LINK ID'))

            if warnings_count > 0:
                st.warning(f"**교통 영향:** {warnings_count}개 도로에서 정체 심화가 예상되어, 교통영향평가 대응이 필요합니다.")
            else:
                st.success("**교통 영향:** 심각한 교통 정체 유발 가능성이 낮아, 인허가 리스크가 적을 것으로 보입니다.")

    else:
        st.info("사이드바에서 변수를 조정한 후 'AI로 종합 분석 실행' 버튼을 눌러주세요.")