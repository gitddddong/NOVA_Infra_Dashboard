import geopandas as gpd
import pandas as pd
import warnings

warnings.filterwarnings('ignore', 'The Shapely GEOS version used')


def create_master_road_file_fixed():
    print("🚀 1단계 (수정): 서울시 도로 마스터 데이터 생성을 다시 시작합니다...")

    try:
        gdf_lv55 = gpd.read_file("seoul_link_lev5.5_2023.shp", encoding='cp949')
        gdf_lv6 = gpd.read_file("seoul_link_lev6_2023.shp", encoding='cp949')
        matching_df = pd.read_csv("level5.5_level6_matchingtable_2023.csv")
        print("✅ 3종류의 소스 데이터를 성공적으로 로드했습니다.")
    except Exception as e:
        print(f"❌ 파일 로드 중 오류 발생: {e}")
        return

    print("⏳ 데이터 결합을 위해 컬럼명을 표준화합니다...")
    gdf_lv55.rename(columns={'k_link_id': 'level5.5_link_id'}, inplace=True)
    gdf_lv6.rename(columns={'link_id': 'level6_link_id'}, inplace=True)

    gdf_lv55['level5.5_link_id'] = gdf_lv55['level5.5_link_id'].astype(int)
    gdf_lv6['level6_link_id'] = gdf_lv6['level6_link_id'].astype(int)
    matching_df['level5.5_link_id'] = matching_df['level5.5_link_id'].astype(int)
    matching_df['level6_link_id'] = matching_df['level6_link_id'].astype(int)
    print("✅ 컬럼명 및 데이터 타입 통일 완료.")

    print("⏳ Level 6의 상세 좌표를 Level 5.5 ID에 연결합니다...")
    geom_lookup = gdf_lv6[['level6_link_id', 'geometry']]
    merged_table = pd.merge(matching_df, geom_lookup, on='level6_link_id')
    merged_gdf = gpd.GeoDataFrame(merged_table, geometry='geometry')
    dissolved_geom = merged_gdf.dissolve(by='level5.5_link_id', aggfunc='first').reset_index()
    print("✅ 좌표 연결 및 병합 완료.")

    print("⏳ 최종 마스터 데이터를 생성합니다...")
    # (✨ 핵심 수정!) 데이터 속성이 유실되지 않도록 병합 방식을 수정했습니다.
    master_gdf = pd.merge(
        gdf_lv55.drop(columns='geometry'),
        dissolved_geom[['level5.5_link_id', 'geometry']],
        on='level5.5_link_id',
        how='inner'  # 양쪽에 모두 ID가 존재하는 도로만 선택
    )
    master_gdf = gpd.GeoDataFrame(master_gdf, geometry='geometry')
    print(f"✅ 마스터 데이터 생성 완료! (총 {len(master_gdf)}개 도로)")

    master_gdf = master_gdf.to_crs(epsg=4326)
    output_filename = 'seoul_roads_master.geojson'
    master_gdf.to_file(output_filename, driver='GeoJSON')

    print(f"\n🎉 1단계 성공! 속성 정보가 포함된 마스터 파일 '{output_filename}'이 생성되었습니다.")


if __name__ == '__main__':
    create_master_road_file_fixed()